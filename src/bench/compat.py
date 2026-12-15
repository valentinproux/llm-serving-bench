"""Compatibility check on the GPU machine: what the installed vLLM supports on this GPU, tested rather than assumed.

Writes `compat.json` with
- versions, GPU names and compute capability;
- the minimum compute capability vLLM declares for each quantization method;
- whether `vllm serve --help` lists the flags the benchmark uses;
- smoke tests: start a server with each option to check, send one request, record success or the error.

    python -m bench.compat --out results/pilot/compat.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

from bench import client, server_metrics, sysinfo
from bench.config import ServerConfig
from bench.server import Server, ServerError

FLAGS = (
    "--quantization",
    "--speculative-config",
    "--enable-prefix-caching",
    "--no-enable-prefix-caching",
    "--tensor-parallel-size",
    "--gpu-memory-utilization",
    "--max-model-len",
    "--served-model-name",
)
QUANT_METHODS = ("awq", "awq_marlin", "gptq", "gptq_marlin")

# One server start per option to check. Small max_model_len: these only check that the option works.
SMOKE = (
    ServerConfig(
        id="smoke-prefix-cache", model="Qwen/Qwen2.5-1.5B-Instruct", enable_prefix_caching=True, max_model_len=2048
    ),
    ServerConfig(id="smoke-awq", model="Qwen/Qwen2.5-7B-Instruct-AWQ", quantization="awq", max_model_len=2048),
    ServerConfig(id="smoke-gptq", model="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", quantization="gptq", max_model_len=2048),
    # Pilot (2026-12-15): a 0.5B draft before the 7B is refused (vocab_size 151936 vs 152064), see
    # docs/compatibilite.md. Replaced by ngram speculative decoding, tested on the AWQ 7B (one T4) and on the
    # fp16 7B (two T4 in tensor parallel), the two 7B set-ups of the plan.
    # Naive reference (bench.hf_server): checks the transformers code path on the GPU before the stage 3 series.
    ServerConfig(id="smoke-transformers", model="Qwen/Qwen2.5-1.5B-Instruct", engine="transformers"),
    ServerConfig(
        id="smoke-spec-ngram-awq",
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        speculative_method="ngram",
        num_speculative_tokens=4,
        prompt_lookup_max=4,
        prompt_lookup_min=2,
        max_model_len=2048,
    ),
    ServerConfig(
        id="smoke-spec-ngram-tp2",
        model="Qwen/Qwen2.5-7B-Instruct",
        tensor_parallel_size=2,
        speculative_method="ngram",
        num_speculative_tokens=4,
        prompt_lookup_max=4,
        prompt_lookup_min=2,
        max_model_len=2048,
    ),
)


def compute_capability() -> list[str] | None:
    return sysinfo._nvidia_smi("compute_cap")


def quant_min_capability() -> dict[str, int | str]:
    out: dict[str, int | str] = {}
    try:
        from vllm.model_executor.layers.quantization import get_quantization_config  # noqa: PLC0415
    except ImportError as e:
        return {"error": f"{type(e).__name__}: {e}"}
    for m in QUANT_METHODS:
        try:
            out[m] = get_quantization_config(m).get_min_capability()
        except Exception as e:  # noqa: BLE001  (record whatever vLLM raises)
            out[m] = f"{type(e).__name__}: {e}"
    return out


def serve_flags(help_path: Path) -> dict[str, bool]:
    try:
        r = subprocess.run(["vllm", "serve", "--help=all"], capture_output=True, text=True, timeout=300)
        text = r.stdout + r.stderr
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e)}
    help_path.write_text(text)
    return {f: f in text for f in FLAGS}


def smoke(cfg: ServerConfig, port: int, log_dir: Path, timeout_s: float) -> dict:
    t0 = time.perf_counter()
    srv = Server(cfg, port, log_dir / f"{cfg.id}.log", timeout_s)
    try:
        srv.start()
    except ServerError as e:
        return {"id": cfg.id, "ok": False, "stage": "start", "error": str(e)[-3000:]}
    try:
        # A prompt with text to repeat, so that ngram speculation has something to match.
        text = "The Loire, the Seine, the Rhone and the Garonne are the four main rivers of France."
        prompt = {"messages": [{"role": "user", "content": f"{text}\nRepeat this sentence twice."}], "max_tokens": 32}
        before = server_metrics.scrape(srv.base_url)
        results, _ = asyncio.run(client.run_load(srv.base_url, cfg.id, [prompt], 1, timeout_s=120))
        r = results[0]
        counters = server_metrics.delta(before, server_metrics.scrape(srv.base_url))
        return {
            "id": cfg.id,
            "ok": r.ok,
            "stage": "request",
            "error": r.error,
            "output_tokens": r.output_tokens,
            "server_counters": counters,
            "startup_s": srv.startup_s,
            "total_s": time.perf_counter() - t0,
            "log_tail": srv.log_tail(15),
        }
    finally:
        srv.stop()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/compat.json")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--only", nargs="*", default=None, help="smoke test ids to run (default: all)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "versions": sysinfo.versions(),
        "compute_capability": compute_capability(),
        "quant_min_capability": quant_min_capability(),
        "serve_flags": serve_flags(out.with_name("vllm_serve_help.txt")),
        "smoke": [],
    }
    out.write_text(json.dumps(report, indent=2))
    for cfg in SMOKE:
        if args.only is not None and cfg.id not in args.only:
            continue
        res = smoke(cfg, args.port, out.parent / "compat_logs", args.timeout)
        print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}), flush=True)
        report["smoke"].append(res)
        out.write_text(json.dumps(report, indent=2))  # written after each test: survives a cut


if __name__ == "__main__":
    main()
