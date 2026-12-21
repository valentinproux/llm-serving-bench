"""Quality of each configuration with lm-evaluation-harness, against the local OpenAI-compatible server.

    python -m bench.quality configs/quality.yaml --lm-eval /tmp/lmeval/bin/lm_eval

Each model is evaluated *as served* (same weights, precision and quantization) and with its own chat template:
- gsm8k: 250 questions drawn with a fixed seed, 5 worked examples, greedy answers of up to 512 tokens;
- mmlu: 20 questions per subject (57 subjects, 1,140 questions) drawn with a fixed seed, no example, scored by
  comparing the log-probabilities of A, B, C and D.

Every server sees the same questions, so two configurations can be compared question by question: the answers are
kept in `results/quality/answers/`. Raw lm-eval output goes to `results/raw/` (not versioned).

lm-eval runs from its own environment (`--lm-eval`): its dependencies must not change those of vLLM.
Resuming works as in bench.run: a (server, task) pair already in the output file is skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from bench import sysinfo
from bench.config import SeriesConfig, ServerConfig, load_series
from bench.run import append_line
from bench.server import Server, ServerError

# Test questions per task in the datasets used by lm-eval 0.4.13 (read on the Hugging Face Hub on 2026-12-21).
GSM8K_SIZE = 1319
MMLU_SIZES = {
    "abstract_algebra": 100,
    "anatomy": 135,
    "astronomy": 152,
    "business_ethics": 100,
    "clinical_knowledge": 265,
    "college_biology": 144,
    "college_chemistry": 100,
    "college_computer_science": 100,
    "college_mathematics": 100,
    "college_medicine": 173,
    "college_physics": 102,
    "computer_security": 100,
    "conceptual_physics": 235,
    "econometrics": 114,
    "electrical_engineering": 145,
    "elementary_mathematics": 378,
    "formal_logic": 126,
    "global_facts": 100,
    "high_school_biology": 310,
    "high_school_chemistry": 203,
    "high_school_computer_science": 100,
    "high_school_european_history": 165,
    "high_school_geography": 198,
    "high_school_government_and_politics": 193,
    "high_school_macroeconomics": 390,
    "high_school_mathematics": 270,
    "high_school_microeconomics": 238,
    "high_school_physics": 151,
    "high_school_psychology": 545,
    "high_school_statistics": 216,
    "high_school_us_history": 204,
    "high_school_world_history": 237,
    "human_aging": 223,
    "human_sexuality": 131,
    "international_law": 121,
    "jurisprudence": 108,
    "logical_fallacies": 163,
    "machine_learning": 112,
    "management": 103,
    "marketing": 234,
    "medical_genetics": 100,
    "miscellaneous": 783,
    "moral_disputes": 346,
    "moral_scenarios": 895,
    "nutrition": 306,
    "philosophy": 311,
    "prehistory": 324,
    "professional_accounting": 282,
    "professional_law": 1534,
    "professional_medicine": 272,
    "professional_psychology": 612,
    "public_relations": 110,
    "security_studies": 245,
    "sociology": 201,
    "us_foreign_policy": 100,
    "virology": 166,
    "world_religions": 171,
}

TASKS = ("gsm8k", "mmlu")
GSM8K_SAMPLE = 250
MMLU_SAMPLE_PER_SUBJECT = 20
MAX_ANSWER_TOKENS = 512
# lm-eval logs one of these when it cuts a prompt, which would silently change the score.
TRUNCATION_MARKS = ("left truncated", "Left truncating")


def sample_indices(task: str, seed: int = 0) -> dict[str, list[int]]:
    """{lm-eval task name: question indices}, the same for every server."""

    def draw(name: str, total: int, n: int) -> list[int]:
        return sorted(random.Random(f"{name}-{seed}").sample(range(total), n))

    if task == "gsm8k":
        return {"gsm8k": draw("gsm8k", GSM8K_SIZE, GSM8K_SAMPLE)}
    if task == "mmlu":
        return {f"mmlu_{s}": draw(f"mmlu_{s}", n, MMLU_SAMPLE_PER_SUBJECT) for s, n in MMLU_SIZES.items()}
    raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")


def lm_eval_command(
    cfg: ServerConfig,
    base_url: str,
    task: str,
    out_dir: Path,
    seed: int = 0,
    num_concurrent: int = 16,
    lm_eval: str = "lm_eval",
) -> list[str]:
    model_args = {
        "model": cfg.id,
        "base_url": f"{base_url.rstrip('/')}/v1/completions",
        "tokenizer": cfg.model,
        "tokenizer_backend": "huggingface",
        "num_concurrent": num_concurrent,
        "max_retries": 3,
        "timeout": 600,
        # lm-eval's defaults (2,048 and 256) would cut prompts and answers.
        "max_length": cfg.max_model_len,
        "max_gen_toks": MAX_ANSWER_TOKENS,
    }
    return [
        lm_eval,
        "run",
        "--model",
        "local-completions",
        "--model_args",
        ",".join(f"{k}={v}" for k, v in model_args.items()),
        "--tasks",
        task,
        "--num_fewshot",
        "5" if task == "gsm8k" else "0",
        "--apply_chat_template",
        "--samples",
        json.dumps(sample_indices(task, seed)),
        "--seed",
        str(seed),
        "--log_samples",
        "--output_path",
        str(out_dir),
    ]


def read_answers(out_dir: Path, task: str) -> dict[str, dict[str, int]]:
    """{metric: {question id: 1 if correct else 0}} from the per-question files of lm-eval."""
    metrics: dict[str, dict[str, int]] = {}
    for path in sorted(out_dir.rglob("samples_*.jsonl")):
        name = path.name.removeprefix("samples_").rsplit("_", 1)[0]
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if task == "gsm8k":
                metric, value = r["filter"], r["exact_match"]
            else:
                metric, value = "acc", r["acc"]
            metrics.setdefault(metric, {})[f"{name}/{r['doc_id']}"] = int(value)
    expected = sum(len(v) for v in sample_indices(task).values())
    counts = {m: len(a) for m, a in metrics.items()}
    if not counts or any(n != expected for n in counts.values()):
        raise ValueError(f"{task}: expected {expected} answers per metric in {out_dir}, got {counts}")
    return metrics


def evaluate(cfg: ServerConfig, base_url: str, task: str, results: Path, seed: int, lm_eval: str) -> dict:
    out_dir = results / "raw" / "lm_eval" / f"{cfg.id}_{task}_{int(time.time())}"
    out_dir.mkdir(parents=True)
    cmd = lm_eval_command(cfg, base_url, task, out_dir, seed, lm_eval=lm_eval)
    log_path = out_dir / "lm_eval.log"
    t0 = time.monotonic()
    with open(log_path, "w") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log_path.read_text(errors="replace")
    if code != 0:
        raise RuntimeError(f"lm-eval failed ({code}) on {cfg.id} {task}:\n{text[-3000:]}")
    if any(mark in text for mark in TRUNCATION_MARKS):
        raise RuntimeError(f"lm-eval truncated prompts on {cfg.id} {task}, see {log_path}")
    metrics = read_answers(out_dir, task)
    answers = results / "quality" / "answers" / f"{cfg.id}_{task}.json"
    answers.parent.mkdir(parents=True, exist_ok=True)
    answers.write_text(json.dumps(metrics, sort_keys=True) + "\n")
    scores = {m: sum(a.values()) / len(a) for m, a in metrics.items()}
    # GSM8K: the last number of the answer. The strict variant also needs the "#### 42" layout: it is kept too.
    main_metric = "flexible-extract" if task == "gsm8k" else "acc"
    return {
        "server_id": cfg.id,
        "task": task,
        "score": scores[main_metric],
        "metric": main_metric,
        "scores": scores,
        "n": len(metrics[main_metric]),
        "seed": seed,
        "duration_s": time.monotonic() - t0,
    }


def run_quality(
    series: SeriesConfig,
    tasks: tuple[str, ...],
    results: Path,
    lm_eval: str = "lm_eval",
    seed: int = 0,
    max_hours: float | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Evaluate every (server, task) pair not yet in the output file. Returns the number of failures."""
    t_start = time.monotonic()
    done = set()
    if series.output.exists():
        done = {(r["server_id"], r["task"]) for r in map(json.loads, series.output.read_text().splitlines())}
    versions, failures = None, 0
    for cfg in series.servers:
        todo = [t for t in tasks if (cfg.id, t) not in done]
        if not todo:
            continue
        if max_hours is not None and (time.monotonic() - t_start) / 3600 > max_hours:
            log(f"time budget of {max_hours} h reached before {cfg.id}")
            return failures + 1
        log(f"== server {cfg.id}: {', '.join(todo)}")
        versions = versions or sysinfo.versions()
        server_log = series.output.with_name(f"{series.output.stem}.server_{cfg.id}.log")
        server = Server(cfg, series.port, server_log, series.server_start_timeout_s)
        try:
            server.start()
        except ServerError as e:
            log(f"!! {e}")
            failures += 1
            continue
        try:
            for task in todo:
                try:
                    row = evaluate(cfg, server.base_url, task, results, seed, lm_eval)
                except (RuntimeError, ValueError) as e:
                    log(f"!! {e}")
                    failures += 1
                    continue
                stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                append_line(series.output, {**row, "server": cfg.to_dict(), "versions": versions, "timestamp": stamp})
                log(f"   {task:6} {row['score']:.3f}  {row['scores']}  n={row['n']}  {row['duration_s'] / 60:.1f} min")
        finally:
            server.stop()
    return failures


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="YAML file with the servers and, under `tasks`, the tasks")
    ap.add_argument("--lm-eval", default="lm_eval", help="lm_eval executable")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--max-hours", type=float, default=None, help="do not start a new server after this many hours")
    args = ap.parse_args(argv)
    series = load_series(args.config)
    tasks = tuple(series.extra.get("tasks", TASKS))
    failures = run_quality(
        series,
        tasks,
        args.results,
        args.lm_eval,
        max_hours=args.max_hours,
        log=lambda s: print(s, flush=True),
    )
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
