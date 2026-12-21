"""Benchmark series configuration: one YAML file describes the servers to start and the points to measure.

A *point* is one (server, workload, concurrency, repetition) measurement. Every point has a stable key derived
from its content, so a run interrupted by a Kaggle timeout can skip the points already in the results file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ENGINES = ("vllm", "transformers", "fake")


@dataclass(frozen=True)
class ServerConfig:
    """Everything that changes how the server is started. Two runs with the same ServerConfig are comparable."""

    id: str
    model: str
    engine: str = "vllm"
    dtype: str = "half"  # T4 (compute capability 7.5) has no bf16
    quantization: str | None = None  # "awq", "gptq" or None
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.90
    # Set explicitly: recent vLLM versions turn prefix caching on by default, which would bias the baseline.
    enable_prefix_caching: bool = False
    # Speculative decoding: a draft model, or "ngram" (prompt lookup: the proposed tokens are copied from an
    # earlier occurrence of the last n tokens in the context, no draft model).
    speculative_model: str | None = None
    num_speculative_tokens: int | None = None
    seed: int = 0
    extra_args: tuple[str, ...] = ()
    # Only used by the "fake" engine (tests and dry runs on a laptop).
    fake_ttft_s: float = 0.02
    fake_token_s: float = 0.002
    # --- Fields added after the first measurements (pilot). They enter the point key only when set, so the
    # keys of earlier results do not change. New fields must follow the same rule (default None).
    speculative_method: str | None = None  # "ngram"; None with speculative_model means a draft model
    prompt_lookup_max: int | None = None  # ngram: longest n-gram searched in the context
    prompt_lookup_min: int | None = None  # ngram: shortest n-gram searched

    def __post_init__(self) -> None:
        if self.engine not in ENGINES:
            raise ValueError(f"unknown engine {self.engine!r}, expected one of {ENGINES}")
        if self.tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be >= 1")
        if self.speculative_method not in (None, "ngram"):
            raise ValueError(f"unknown speculative_method {self.speculative_method!r}")
        if self.speculative_method == "ngram":
            if self.speculative_model is not None:
                raise ValueError("ngram speculative decoding uses no draft model")
            if None in (self.num_speculative_tokens, self.prompt_lookup_max, self.prompt_lookup_min):
                raise ValueError("ngram needs num_speculative_tokens, prompt_lookup_max and prompt_lookup_min")
        elif (self.speculative_model is None) != (self.num_speculative_tokens is None):
            raise ValueError("speculative_model and num_speculative_tokens go together")
        if self.prompt_lookup_max is not None and self.speculative_method != "ngram":
            raise ValueError("prompt_lookup_* only apply to speculative_method ngram")

    @property
    def speculative(self) -> bool:
        return self.num_speculative_tokens is not None

    @property
    def num_gpus(self) -> int:
        return self.tensor_parallel_size

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["extra_args"] = list(self.extra_args)
        for f in LATE_FIELDS:
            if d[f] is None:
                del d[f]
        return d


LATE_FIELDS = ("speculative_method", "prompt_lookup_max", "prompt_lookup_min")


@dataclass(frozen=True)
class SeriesConfig:
    name: str
    output: Path
    servers: tuple[ServerConfig, ...]
    workloads: tuple[str, ...]
    concurrency: tuple[int, ...]
    repetitions: int = 3
    warmup_requests: int = 8
    # Requests per measured point: max(min_requests, requests_per_concurrency * concurrency).
    # Several "waves" per point so that a closed-loop client reaches a steady state.
    min_requests: int = 32
    requests_per_concurrency: int = 4
    workloads_dir: Path = Path("workloads")
    port: int = 8000
    server_start_timeout_s: float = 900.0
    request_timeout_s: float = 600.0
    # Sample GPU clocks, power and temperature every second into <output stem>.gpu.csv.
    gpu_log: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def num_requests(self, concurrency: int) -> int:
        return max(self.min_requests, self.requests_per_concurrency * concurrency)


@dataclass(frozen=True)
class Point:
    server: ServerConfig
    workload: str
    concurrency: int
    repetition: int
    # First prompt of this point in the workload file. Points of one server use disjoint slices (warmup included),
    # so no prompt is ever sent twice to the same server: a repeated prompt would hit the prefix cache.
    prompt_start: int

    @property
    def key(self) -> str:
        return point_key(self.server, self.workload, self.concurrency, self.repetition)


def point_key(server: ServerConfig, workload: str, concurrency: int, repetition: int) -> str:
    payload = json.dumps(
        {"server": server.to_dict(), "workload": workload, "concurrency": concurrency, "rep": repetition},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_series(path: str | Path) -> SeriesConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    defaults = raw.pop("server_defaults", {}) or {}
    servers = []
    for s in raw.pop("servers"):
        merged = {**defaults, **s}
        if "extra_args" in merged:
            merged["extra_args"] = tuple(merged["extra_args"])
        servers.append(ServerConfig(**merged))
    ids = [s.id for s in servers]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate server ids in {path}: {ids}")
    known = set(SeriesConfig.__dataclass_fields__) - {"servers", "extra"}
    extra = {k: raw.pop(k) for k in list(raw) if k not in known}
    return SeriesConfig(
        name=raw.pop("name"),
        output=Path(raw.pop("output")),
        servers=tuple(servers),
        workloads=tuple(raw.pop("workloads")),
        concurrency=tuple(int(c) for c in raw.pop("concurrency")),
        workloads_dir=Path(raw.pop("workloads_dir", "workloads")),
        extra=extra,
        **raw,
    )


def expand(series: SeriesConfig) -> list[Point]:
    """All points of the series, in execution order: grouped by server (one server start each)."""
    points = []
    for server in series.servers:
        for workload in series.workloads:
            start = 0
            for c in series.concurrency:
                for rep in range(series.repetitions):
                    points.append(Point(server, workload, c, rep, start))
                    start += series.warmup_requests + series.num_requests(c)
    return points


def prompts_needed(series: SeriesConfig) -> int:
    """Prompts each workload file must hold for this series."""
    per_c = [series.warmup_requests + series.num_requests(c) for c in series.concurrency]
    return series.repetitions * sum(per_c)
