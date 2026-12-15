"""Software versions and GPU memory, recorded with every result line. Everything degrades to None on a laptop."""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata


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
