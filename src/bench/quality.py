"""Quality of a served configuration with lm-evaluation-harness, against the local OpenAI-compatible server.

The model is evaluated *as served* (same quantization, same speculative decoding), through the completions
endpoint. GSM8K uses 250 questions drawn with a fixed seed, not the first 250 of the file.

    python -m bench.quality --server-id qwen7b-awq --model Qwen/Qwen2.5-7B-Instruct-AWQ --task gsm8k

Status: the command line is unit-tested; the flags must be checked against the lm-eval version installed on
Kaggle before stage 4 (`--samples` in particular is recent), and the result noted in docs/compatibilite.md.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

TASKS = {
    # task: (number of test questions in lm-eval's split, sample size, metric key in lm-eval's results)
    "gsm8k": (1319, 250, "exact_match,strict-match"),
}


def sample_indices(task: str, seed: int = 0) -> list[int]:
    total, n, _ = TASKS[task]
    return sorted(random.Random(f"{task}-{seed}").sample(range(total), n))


def lm_eval_command(
    model_name: str, tokenizer: str, base_url: str, task: str, out_dir: Path, seed: int = 0, num_concurrent: int = 16
) -> list[str]:
    model_args = ",".join(
        [
            f"model={model_name}",
            f"base_url={base_url.rstrip('/')}/v1/completions",
            f"tokenizer={tokenizer}",
            f"num_concurrent={num_concurrent}",
            "max_retries=3",
            "tokenized_requests=False",
        ]
    )
    return [
        "lm_eval",
        "--model",
        "local-completions",
        "--model_args",
        model_args,
        "--tasks",
        task,
        "--samples",
        json.dumps({task: sample_indices(task, seed)}),
        "--seed",
        str(seed),
        "--output_path",
        str(out_dir),
    ]


def read_score(out_dir: Path, task: str) -> float:
    files = sorted(out_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no lm-eval results under {out_dir}")
    res = json.loads(files[-1].read_text())["results"][task]
    return float(res[TASKS[task][2]])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-id", required=True, help="served model name (ServerConfig.id)")
    ap.add_argument("--model", required=True, help="Hugging Face repo, for the tokenizer")
    ap.add_argument("--task", default="gsm8k", choices=sorted(TASKS))
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)

    out_dir = Path(args.results) / "quality" / "lm_eval" / args.server_id
    cmd = lm_eval_command(args.server_id, args.model, args.base_url, args.task, out_dir, args.seed)
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    score = read_score(out_dir, args.task)
    row = {
        "server_id": args.server_id,
        "task": args.task,
        "score": score,
        "seed": args.seed,
        "n": TASKS[args.task][1],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(Path(args.results) / "quality" / f"{args.server_id}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(row)


if __name__ == "__main__":
    main()
