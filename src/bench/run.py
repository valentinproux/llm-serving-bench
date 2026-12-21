"""Run a benchmark series from a YAML file and append one JSON line per measured point.

    python -m bench.run configs/pilot.yaml
    python -m bench.run configs/pilot.yaml --list      # show the points still to measure

Resuming: a point whose key is already in the output file is skipped, so after a Kaggle cut the same command
continues where it stopped. Lines are flushed and synced one by one. A server that fails to start is logged to
`<output>.errors.jsonl` and the series goes on with the next server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

from bench import client, server_metrics, sysinfo, workloads
from bench.config import Point, SeriesConfig, expand, load_series, prompts_needed
from bench.server import Server, ServerError

SCHEMA_VERSION = 1


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            keys.add(json.loads(line)["key"])
        except (json.JSONDecodeError, KeyError):
            continue  # a line cut by a crash: the point will be measured again
    return keys


def append_line(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def measure_point(series: SeriesConfig, point: Point, base_url: str, pool: list[dict]) -> dict:
    n = series.num_requests(point.concurrency)
    w = series.warmup_requests
    chunk = pool[point.prompt_start : point.prompt_start + w + n]
    warm, measured = chunk[:w], chunk[w:]
    model, seed = point.server.id, point.server.seed
    if warm:
        asyncio.run(client.run_load(base_url, model, warm, point.concurrency, series.request_timeout_s, seed))
    before = server_metrics.scrape(base_url)
    started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    results, duration = asyncio.run(
        client.run_load(base_url, model, measured, point.concurrency, series.request_timeout_s, seed)
    )
    summary = client.summarize(results, duration, expected_output_tokens=measured[0]["max_tokens"])
    # With duration_s, the window of the measured requests: lines a point up with the GPU log.
    summary["started_at"] = started_at
    # Speculative decoding and prefix cache counters over the measured requests only (warmup excluded).
    summary["server_counters"] = server_metrics.delta(before, server_metrics.scrape(base_url))
    return summary


def run_series(
    series: SeriesConfig,
    max_hours: float | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Measure every point not yet in the output file. Returns the number of points measured."""
    gpu_csv = series.output.with_name(f"{series.output.stem}.gpu.csv")
    with sysinfo.gpu_log(gpu_csv) if series.gpu_log else nullcontext():
        return _run_series(series, max_hours, log)


def _run_series(series: SeriesConfig, max_hours: float | None, log: Callable[[str], None]) -> int:
    t_start = time.monotonic()
    out = series.output
    done = done_keys(out)
    todo = [p for p in expand(series) if p.key not in done]
    log(f"[{series.name}] {len(todo)} points to measure, {len(done)} already done -> {out}")
    if not todo:
        return 0

    pools = {name: workloads.load(series.workloads_dir, name) for name in series.workloads}
    need = prompts_needed(series)
    for name, pool in pools.items():
        if len(pool) < need:
            raise ValueError(f"workload {name} has {len(pool)} prompts, this series needs {need}")

    vers = sysinfo.versions()
    measured = 0
    for _, group in groupby(todo, key=lambda p: p.server.id):
        points = list(group)
        cfg = points[0].server
        if max_hours is not None and (time.monotonic() - t_start) / 3600 > max_hours:
            log(f"time budget of {max_hours} h reached, stopping before server {cfg.id}")
            break
        log(f"== server {cfg.id}: {len(points)} points")
        server = Server(
            cfg, series.port, out.with_name(f"{out.stem}.server_{cfg.id}.log"), series.server_start_timeout_s
        )
        try:
            server.start()
        except ServerError as e:
            log(f"!! {e}")
            append_line(
                out.with_name(f"{out.stem}.errors.jsonl"), {"server_id": cfg.id, "error": str(e), "timestamp": now()}
            )
            continue
        log(f"   ready in {server.startup_s:.0f} s")
        try:
            for p in points:
                if max_hours is not None and (time.monotonic() - t_start) / 3600 > max_hours:
                    log(f"time budget of {max_hours} h reached")
                    return measured
                metrics = measure_point(series, p, server.base_url, pools[p.workload])
                row = {
                    "schema_version": SCHEMA_VERSION,
                    "key": p.key,
                    "series": series.name,
                    "server_id": cfg.id,
                    "server": cfg.to_dict(),
                    "num_gpus": cfg.num_gpus,
                    "workload": p.workload,
                    "concurrency": p.concurrency,
                    "repetition": p.repetition,
                    "warmup_requests": series.warmup_requests,
                    "prompt_start": p.prompt_start,
                    **metrics,
                    "gpu_memory_used_mib": sysinfo.gpu_memory_used_mib(),
                    "server_startup_s": server.startup_s,
                    "versions": vers,
                    "hostname": socket.gethostname(),
                    "timestamp": now(),
                }
                append_line(out, row)
                measured += 1
                tps = metrics["output_tokens_per_s"] or 0
                ttft = (metrics["ttft_p50_s"] or float("nan")) * 1000
                log(
                    f"   {p.workload:13} c={p.concurrency:<3} rep={p.repetition}  {tps:8.1f} tok/s  "
                    f"TTFT p50 {ttft:7.1f} ms  errors {metrics['num_errors']}"
                )
        finally:
            server.stop()
    return measured


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--list", action="store_true", help="list the points still to measure and exit")
    ap.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="do not start a new point after this many hours (Kaggle sessions are capped)",
    )
    args = ap.parse_args(argv)
    series = load_series(args.config)
    if args.list:
        done = done_keys(series.output)
        for p in expand(series):
            if p.key not in done:
                print(f"{p.server.id:24} {p.workload:13} c={p.concurrency:<3} rep={p.repetition} key={p.key}")
        print(f"prompts needed per workload: {prompts_needed(series)}")
        return
    run_series(series, max_hours=args.max_hours, log=lambda s: print(s, flush=True))
    sys.exit(0)


if __name__ == "__main__":
    main()
