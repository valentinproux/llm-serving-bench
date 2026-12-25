"""Tables and figures from the result files. Re-running it regenerates everything from results/.

    python -m bench.analyze                  # figures in figures/, table in README.md
    python -m bench.analyze --results results --no-readme

Cost for one million generated tokens = hourly price of the GPUs / (output tokens per second * 3600) * 1e6.
The hourly price lives in configs/pricing.yaml, with its source and the date it was read; while it is empty the
cost columns stay empty rather than show an invented figure.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"
METRICS = (
    "ttft_p50_s",
    "ttft_p99_s",
    "tpot_p50_s",
    "tpot_p99_s",
    "latency_p50_s",
    "latency_p99_s",
    "output_tokens_per_s",
    "requests_per_s",
)
CV_THRESHOLD = 0.10  # repetitions must agree within 10 % (stage 2 criterion)


# Checks, not results: the pilot validated the harness and the dry run uses the fake server. The pilot measured
# the same 1.5B configuration as stage 3 (same point keys); stage 3 measures it again in its own session.
EXCLUDED_SERIES = ("pilot", "dry_run", "attn_diag", "clock_diag")


def load_rows(results_dir: Path, exclude_series: tuple[str, ...] = EXCLUDED_SERIES) -> list[dict]:
    rows = []
    for path in sorted(results_dir.rglob("*.jsonl")):
        if path.name.endswith(".errors.jsonl") or path.parent.name == "quality":
            continue
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "key" in row and "output_tokens_per_s" in row and row.get("series") not in exclude_series:
                rows.append(row)
    # A point measured by several series, or fetched twice, counts once: the latest measurement wins. Stage 4 thus
    # replaces the fp16 7B points of stage 3 by those measured in the same session as AWQ and GPTQ.
    rows.sort(key=lambda r: r.get("timestamp") or "")
    return list({r["key"]: r for r in rows}.values())


def load_quality(results_dir: Path) -> dict[str, dict[str, float]]:
    """{server_id: {task: score}} from results/quality/*.jsonl (written by bench.quality)."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for path in sorted((results_dir / "quality").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[r["server_id"]][r["task"]] = r["score"]
    return dict(out)


def num_questions(results_dir: Path, task: str) -> int | None:
    """Questions per server for `task`, or None when servers did not answer the same number."""
    counts = {
        r["n"]
        for path in (results_dir / "quality").glob("*.jsonl")
        for r in map(json.loads, path.read_text().splitlines())
        if r["task"] == task
    }
    return counts.pop() if len(counts) == 1 else None


def quality_table(results_dir: Path, reference: str = "qwen7b-fp16-tp2") -> str | None:
    """Scores with a 95 % interval, and the difference with the reference on the same questions."""
    answers: dict[tuple[str, str], dict[str, int]] = {}
    for path in sorted((results_dir / "quality").glob("*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            f = results_dir / "quality" / "answers" / f"{r['server_id']}_{r['task']}.json"
            answers[r["task"], r["server_id"]] = json.loads(f.read_text())[r["metric"]]
    if not answers:
        return None

    def mean_ci(values: list[int]) -> tuple[float, float]:
        return 100 * float(np.mean(values)), 100 * 1.96 * float(np.std(values, ddof=1)) / len(values) ** 0.5

    lines = [
        f"| Task | Server | Questions | Score (%) | Difference with {reference} (points) |",
        "|---|---|---|---|---|",
    ]
    for (task, sid), a in sorted(answers.items()):
        score, ci = mean_ci(list(a.values()))
        ref, diff = answers.get((task, reference)), ""
        if ref and sid != reference:
            # Paired: both servers answered the same questions, so the interval is that of the per-question gap.
            d, dci = mean_ci([a[q] - ref[q] for q in a])
            diff = f"{d:+.1f} ± {dci:.1f}"
        lines.append(f"| {task} | {sid} | {len(a)} | {score:.1f} ± {ci:.1f} | {diff} |")
    return "\n".join(lines)


def load_price(path: Path) -> float | None:
    if not path.exists():
        return None
    price = (yaml.safe_load(path.read_text()) or {}).get("t4_hourly_eur")
    return float(price) if price is not None else None


def cost_per_million(tokens_per_s: float | None, num_gpus: int, gpu_hourly: float | None) -> float | None:
    if gpu_hourly is None or not tokens_per_s:
        return None
    return gpu_hourly * num_gpus / (tokens_per_s * 3600) * 1e6


def aggregate(rows: list[dict], gpu_hourly: float | None = None) -> list[dict]:
    """One entry per (server, workload, concurrency): mean over repetitions and coefficient of variation."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["server_id"], r["workload"], r["concurrency"])].append(r)
    out = []
    for (sid, wl, c), rs in sorted(groups.items()):
        agg = {
            "server_id": sid,
            "workload": wl,
            "concurrency": c,
            "repetitions": len(rs),
            "num_gpus": rs[0]["num_gpus"],
            "server": rs[0]["server"],
            "num_errors": sum(r["num_errors"] for r in rs),
            "length_mismatches": sum(r.get("length_mismatches") or 0 for r in rs),
        }
        for m in METRICS:
            vals = [r[m] for r in rs if r.get(m) is not None]
            agg[m] = float(np.mean(vals)) if vals else None
        tps = [r["output_tokens_per_s"] for r in rs if r.get("output_tokens_per_s")]
        agg["tps_cv"] = float(np.std(tps) / np.mean(tps)) if len(tps) > 1 else None
        agg["cost_per_m_tokens_eur"] = cost_per_million(agg["output_tokens_per_s"], agg["num_gpus"], gpu_hourly)
        out.append(agg)
    return out


def pareto_front(points: list[tuple[float, float]]) -> list[int]:
    """Indices of points not dominated when minimizing cost (x) and maximizing quality (y), by increasing cost."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    front, best = [], -math.inf
    for i in order:
        if points[i][1] > best:
            front.append(i)
            best = points[i][1]
    return front


def _fmt(x: float | None, scale: float = 1.0, digits: int = 1) -> str:
    return "" if x is None else f"{x * scale:.{digits}f}"


def markdown_table(aggs: list[dict]) -> str:
    with_cost = any(a["cost_per_m_tokens_eur"] is not None for a in aggs)  # no price, no empty column
    head = (
        "| Server | Workload | Conc. | Output tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | "
        f"Latency p99 (s) | {'Cost / 1M tok (EUR) | ' if with_cost else ''}CV tok/s |"
    )
    sep = "|" + "---|" * (10 if with_cost else 9)
    lines = [head, sep]
    for a in aggs:
        cost = f"{_fmt(a['cost_per_m_tokens_eur'], 1, 3)} | " if with_cost else ""
        lines.append(
            f"| {a['server_id']} | {a['workload']} | {a['concurrency']} | {_fmt(a['output_tokens_per_s'])} | "
            f"{_fmt(a['ttft_p50_s'], 1000)} | {_fmt(a['ttft_p99_s'], 1000)} | {_fmt(a['tpot_p50_s'], 1000)} | "
            f"{_fmt(a['latency_p99_s'], 1, 2)} | {cost}"
            f"{_fmt(a['tps_cv'], 100)} % |"
        )
    return "\n".join(lines)


def readme_block(speed: str, quality: str | None) -> str:
    """Generated part of the README: quality in the open, the long speed table folded."""
    parts = [f"### Quality\n\n{quality}\n"] if quality else []
    parts.append(
        "### Speed\n\n<details>\n<summary>Every measured point (mean of 3 repetitions)</summary>\n\n"
        f"{speed}\n\n</details>"
    )
    return "\n".join(parts)


def update_readme(readme: Path, table: str) -> bool:
    text = readme.read_text()
    if README_START not in text or README_END not in text:
        return False
    before, rest = text.split(README_START, 1)
    _, after = rest.split(README_END, 1)
    readme.write_text(f"{before}{README_START}\n{table}\n{README_END}{after}")
    return True


def plot_latency_throughput(aggs: list[dict], fig_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for wl in sorted({a["workload"] for a in aggs}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        sub = [a for a in aggs if a["workload"] == wl]
        for sid in sorted({a["server_id"] for a in sub}):
            pts = sorted((a for a in sub if a["server_id"] == sid), key=lambda a: a["concurrency"])
            x = [a["output_tokens_per_s"] for a in pts]
            for ax, metric in ((ax1, "tpot_p50_s"), (ax2, "ttft_p50_s")):
                y = [(a[metric] or float("nan")) * 1000 for a in pts]
                ax.plot(x, y, marker="o", label=sid)
                for xi, yi, a in zip(x, y, pts):
                    ax.annotate(str(a["concurrency"]), (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax1.set(xlabel="output tokens / s", ylabel="time per output token, p50 (ms)")
        ax2.set(xlabel="output tokens / s", ylabel="time to first token, p50 (ms)", yscale="log")
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
        ax1.legend(fontsize=8)
        fig.suptitle(f"Latency vs throughput, workload '{wl}' (labels: concurrent requests)")
        fig.tight_layout()
        path = fig_dir / f"latency_throughput_{wl}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def quality_cost_points(aggs: list[dict], quality: dict[str, dict[str, float]], task: str, workload: str) -> list[dict]:
    """For each server with a quality score: its lowest cost on `workload` (at its best concurrency)."""
    pts = []
    for sid, scores in quality.items():
        if task not in scores:
            continue
        cands = [
            a
            for a in aggs
            if a["server_id"] == sid and a["workload"] == workload and a["cost_per_m_tokens_eur"] is not None
        ]
        if cands:
            best = min(cands, key=lambda a: a["cost_per_m_tokens_eur"])
            pts.append(
                {
                    "server_id": sid,
                    "cost": best["cost_per_m_tokens_eur"],
                    "quality": scores[task],
                    "concurrency": best["concurrency"],
                    "num_gpus": best["num_gpus"],
                }
            )
    return pts


def plot_quality_cost(
    pts: list[dict], task: str, workload: str, fig_dir: Path, questions: int | None = None
) -> Path | None:
    """Central figure. With the number of questions, each score gets its 95 % interval (normal approximation)."""
    if not pts:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    blue, muted = "#257de0", "#666666"
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xy = [(p["cost"], 100 * p["quality"]) for p in pts]
    front = pareto_front(xy)
    ax.step(
        [xy[i][0] for i in front], [xy[i][1] for i in front], where="post", color=muted, linewidth=1.5, linestyle="--"
    )
    for i, (p, (x, y)) in enumerate(zip(pts, xy)):
        on_front = i in front
        if questions:
            half = 1.96 * (y * (100 - y) / questions) ** 0.5
            ax.errorbar(x, y, yerr=half, color=blue if on_front else muted, alpha=0.45, linewidth=1.5)
        ax.scatter(
            x, y, s=60, zorder=3, edgecolors=blue if on_front else muted, facecolors=blue if on_front else "white"
        )
        gpus = f", {p['num_gpus']} GPUs" if p.get("num_gpus", 1) > 1 else ""
        # A close neighbor on the right: the name goes on the left.
        left = any(q[0] > x and math.log(q[0] / x) < 0.35 for q in xy)
        ax.annotate(
            f"{p['server_id']}{gpus}\n{y:.0f} %, €{x:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=(-8 if left else 8, 4),
            ha="right" if left else "left",
            va="bottom",
            fontsize=8.5,
        )
    lo, hi = min(x for x, _ in xy), max(x for x, _ in xy)
    ticks = [t for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 50) if lo * 0.8 <= t <= hi * 1.5]
    ax.set_xscale("log")
    ax.set_xlim(lo * 0.85, hi * 1.6)  # room for the labels on the right
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"€{v:g}"))
    ax.set_xlabel(f"cost per 1M generated tokens, '{workload}' workload at its cheapest load (log scale)", color=muted)
    ax.set_ylabel(f"{task.upper()} score (%)", color=muted)
    ax.set_title("Quality against cost: filled points and dashed line = best trade-offs", loc="left", fontsize=11)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=muted)
    fig.tight_layout()
    path = fig_dir / f"quality_vs_cost_{task}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def variability_report(aggs: list[dict]) -> list[str]:
    bad = [a for a in aggs if a["tps_cv"] is not None and a["tps_cv"] >= CV_THRESHOLD]
    return [f"{a['server_id']} {a['workload']} c={a['concurrency']}: CV {a['tps_cv']:.1%}" for a in bad]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--exclude-series", nargs="*", default=list(EXCLUDED_SERIES), help="series to leave out")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--pricing", default="configs/pricing.yaml")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--no-readme", action="store_true")
    ap.add_argument("--quality-task", default="gsm8k")
    ap.add_argument("--cost-workload", default="batch")
    args = ap.parse_args(argv)

    results, fig_dir = Path(args.results), Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    qtable = quality_table(results)
    if qtable:
        print(qtable)
    rows = load_rows(results, exclude_series=tuple(args.exclude_series))
    if not rows:
        print(f"no result lines under {results}/")
        return
    price = load_price(Path(args.pricing))
    if price is None:
        print(f"note: no T4 hourly price in {args.pricing}, cost columns left empty")
    aggs = aggregate(rows, price)
    table = markdown_table(aggs)
    print(table)

    for p in plot_latency_throughput(aggs, fig_dir):
        print(f"wrote {p}")
    pts = quality_cost_points(aggs, load_quality(results), args.quality_task, args.cost_workload)
    questions = num_questions(results, args.quality_task)
    path = plot_quality_cost(pts, args.quality_task, args.cost_workload, fig_dir, questions)
    print(f"wrote {path}" if path else "quality vs cost figure skipped (needs quality scores and a price)")

    issues = [
        f"{a['server_id']} {a['workload']} c={a['concurrency']}: {a['num_errors']} errors, "
        f"{a['length_mismatches']} length mismatches"
        for a in aggs
        if a["num_errors"] or a["length_mismatches"]
    ]
    for line in variability_report(aggs) + issues:
        print("warning:", line)
    if not args.no_readme:
        ok = update_readme(Path(args.readme), readme_block(table, qtable))
        print("README table updated" if ok else f"no {README_START} markers in {args.readme}, table not written")


if __name__ == "__main__":
    main()
