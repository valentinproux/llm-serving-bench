"""Plot GPU clocks during the clock_diag series (7B on two T4, chat, one vs four requests at a time).

python scripts/plot_clock_diag.py      # writes figures/clock_diag_7b_chat.png
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIAG = Path("results/diag")
OUT = Path("figures/clock_diag_7b_chat.png")
COLORS = ("#257de0", "#f47230")  # colorblind-safe pair
INK, MUTED = "#191919", "#666666"


def load_samples(path: Path) -> list[tuple[datetime, int, float]]:
    """(time, GPU index, clock in MHz). Kaggle machines run in UTC, like the timestamps of the result lines."""
    with open(path) as f:
        rows = csv.DictReader(f, skipinitialspace=True)
        return [
            (
                datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f"),
                int(r["index"]),
                float(r["clocks.current.sm [MHz]"]),
            )
            for r in rows
        ]


def main() -> None:
    samples = load_samples(DIAG / "clock_diag.gpu.csv")
    points = [json.loads(line) for line in (DIAG / "clock_diag.jsonl").read_text().splitlines()]
    points = [p for p in points if p["num_gpus"] == 2 and p["workload"] == "chat" and p["repetition"] == 0]

    fig, axes = plt.subplots(len(points), 1, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, p in zip(axes, points):
        start = datetime.fromisoformat(p["started_at"]).replace(tzinfo=None)
        end = start + timedelta(seconds=p["duration_s"])
        for gpu, color in enumerate(COLORS):
            pts = [((t - start).total_seconds(), mhz) for t, g, mhz in samples if g == gpu and start <= t <= end]
            ax.plot(*zip(*pts), color=color, linewidth=2, label=f"GPU {gpu}")
        requests = f"{p['concurrency']} request{'s' if p['concurrency'] > 1 else ''} at a time"
        ax.set_title(
            f"{requests}: {p['output_tokens_per_s']:.0f} tokens/s, {1000 * p['tpot_p50_s']:.0f} ms per token",
            loc="left",
            fontsize=10,
            color=INK,
        )
        ax.set_ylabel("core clock (MHz)", color=MUTED)
        ax.set_ylim(0, 1700)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[-1].set_xlabel("seconds since the start of the measurement", color=MUTED)
    fig.suptitle("Qwen2.5-7B fp16 on two T4, chat: clocks under the power cap", x=0.01, ha="left", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
