"""Start and stop the server under test with a given ServerConfig.

vLLM runs as `vllm serve` in its own process group, so that stopping it also stops the tensor-parallel workers.
The server's output goes to a log file next to the results: on Kaggle a failing command does not stop the
notebook, so the log is the only trace of what went wrong.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from bench.config import ServerConfig


def vllm_command(cfg: ServerConfig, port: int) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        cfg.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        cfg.id,
        "--dtype",
        cfg.dtype,
        "--tensor-parallel-size",
        str(cfg.tensor_parallel_size),
        "--max-model-len",
        str(cfg.max_model_len),
        "--gpu-memory-utilization",
        str(cfg.gpu_memory_utilization),
        "--seed",
        str(cfg.seed),
        # Always explicit: the default changed between vLLM versions.
        "--enable-prefix-caching" if cfg.enable_prefix_caching else "--no-enable-prefix-caching",
    ]
    if cfg.quantization:
        cmd += ["--quantization", cfg.quantization]
    if cfg.speculative_method == "ngram":
        spec = {
            "method": "ngram",
            "num_speculative_tokens": cfg.num_speculative_tokens,
            "prompt_lookup_max": cfg.prompt_lookup_max,
            "prompt_lookup_min": cfg.prompt_lookup_min,
        }
        cmd += ["--speculative-config", json.dumps(spec)]
    elif cfg.speculative_model:
        spec = {"model": cfg.speculative_model, "num_speculative_tokens": cfg.num_speculative_tokens}
        cmd += ["--speculative-config", json.dumps(spec)]
    return cmd + list(cfg.extra_args)


def fake_command(cfg: ServerConfig, port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "bench.fake_server",
        "--port",
        str(port),
        "--model",
        cfg.id,
        "--ttft",
        str(cfg.fake_ttft_s),
        "--token",
        str(cfg.fake_token_s),
    ] + list(cfg.extra_args)


def transformers_command(cfg: ServerConfig, port: int) -> list[str]:
    if cfg.tensor_parallel_size != 1 or cfg.quantization or cfg.speculative or cfg.enable_prefix_caching:
        raise ValueError(f"{cfg.id}: the transformers reference runs one fp16 model on one GPU, without options")
    return [
        sys.executable, "-m", "bench.hf_server",
        "--model", cfg.model, "--served-model-name", cfg.id, "--port", str(port),
        "--dtype", {"half": "float16", "float16": "float16"}[cfg.dtype], "--seed", str(cfg.seed),
    ] + list(cfg.extra_args)  # fmt: skip


def command(cfg: ServerConfig, port: int) -> list[str]:
    if cfg.engine == "vllm":
        return vllm_command(cfg, port)
    if cfg.engine == "transformers":
        return transformers_command(cfg, port)
    return fake_command(cfg, port)


def server_env() -> dict[str, str]:
    env = dict(os.environ)
    # Known pitfalls on Kaggle (see the thesis project): fork breaks CUDA in workers, and JAX, when some library
    # imports it, grabs GPU memory unless forced onto the CPU.
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env.setdefault("JAX_PLATFORMS", "cpu")
    return env


class ServerError(RuntimeError):
    pass


class Server:
    def __init__(self, cfg: ServerConfig, port: int, log_path: Path, start_timeout_s: float = 900.0):
        self.cfg = cfg
        self.port = port
        self.log_path = log_path
        self.start_timeout_s = start_timeout_s
        self.proc: subprocess.Popen | None = None
        self.startup_s: float | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = command(self.cfg, self.port)
        log = open(self.log_path, "a")
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        log.flush()
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=server_env(), start_new_session=True
        )
        log.close()  # the child keeps its own handle
        self._wait_ready()
        self.startup_s = time.perf_counter() - t0

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.start_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise ServerError(
                    f"server exited with code {self.proc.returncode}, see {self.log_path}:\n" + self.log_tail()
                )
            try:
                if httpx.get(self.base_url + "/health", timeout=2).status_code == 200:
                    models = httpx.get(self.base_url + "/v1/models", timeout=5).json()
                    if any(m["id"] == self.cfg.id for m in models["data"]):
                        return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        self.stop()
        raise ServerError(
            f"server not ready after {self.start_timeout_s:.0f} s, see {self.log_path}:\n" + self.log_tail()
        )

    def log_tail(self, n: int = 40) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def stop(self, timeout_s: float = 60.0) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        pgid = os.getpgid(self.proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            self.proc.wait()

    def __enter__(self) -> Server:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
