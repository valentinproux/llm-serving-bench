"""Software versions, GPU memory and GPU clocks, recorded with the results. Everything degrades to None on a laptop."""

from __future__ import annotations

import platform
import subprocess
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path


def _pkg(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _nvidia_smi(query: str) -> list[str] | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in out.strip().splitlines() if line.strip()]


def versions() -> dict:
    cuda = None
    try:
        import torch  # noqa: PLC0415  (optional, heavy)

        cuda = torch.version.cuda
    except ImportError:
        pass
    driver = _nvidia_smi("driver_version")
    gpus = _nvidia_smi("name")
    return {
        "vllm": _pkg("vllm"),
        "torch": _pkg("torch"),
        "transformers": _pkg("transformers"),
        "cuda": cuda,
        "driver": driver[0] if driver else None,
        "gpus": gpus,
        "python": platform.python_version(),
    }


def gpu_memory_used_mib() -> list[int] | None:
    """Memory used on each GPU, from nvidia-smi (includes all processes: the server runs in another one)."""
    rows = _nvidia_smi("memory.used")
    return [int(float(x)) for x in rows] if rows else None


GPU_LOG_FIELDS = "timestamp,index,pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw,temperature.gpu"
# Why the clock is below its maximum (bit mask). The field was renamed, so ask the driver which name it knows.
THROTTLE_FIELDS = ("clocks_event_reasons.active", "clocks_throttle_reasons.active")


@contextmanager
def gpu_log(path: Path):
    """Sample every GPU once per second into a CSV file while the block runs. Does nothing without nvidia-smi."""
    if _nvidia_smi(GPU_LOG_FIELDS) is None:
        yield False
        return
    fields = GPU_LOG_FIELDS
    for name in THROTTLE_FIELDS:
        if _nvidia_smi(name) is not None:
            fields += f",{name}"
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,nounits", "--loop=1"],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        try:
            yield True
        finally:
            proc.terminate()
            proc.wait(timeout=10)
