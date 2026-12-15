"""Asynchronous streaming client for an OpenAI-compatible server (vLLM, or the fake server in tests).

Definitions (the same as vLLM's own benchmark, so the two can be cross-checked):
- TTFT, time to first token: from sending the request to receiving the first chunk with generated text.
- TPOT, time per output token: (latency - TTFT) / (output tokens - 1), the mean gap between later tokens.
- Latency: from sending the request to receiving the last chunk.
- Output throughput: generated tokens of all successful requests / wall time of the whole point.

The load is a closed loop: `concurrency` workers each send one request, wait for the full answer, then send the
next one. This is what "N concurrent users" means here.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

import httpx
import numpy as np


@dataclass
class RequestResult:
    ok: bool
    ttft_s: float | None = None
    latency_s: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None

    @property
    def tpot_s(self) -> float | None:
        if not self.ok or self.output_tokens is None or self.output_tokens < 2:
            return None
        return (self.latency_s - self.ttft_s) / (self.output_tokens - 1)


def request_body(model: str, prompt: dict, seed: int = 0) -> dict:
    n = prompt["max_tokens"]
    return {
        "model": model,
        "messages": prompt["messages"],
        "max_tokens": n,
        # Fixed output length: generation never stops early on an end-of-sequence token.
        # Both are vLLM extensions of the OpenAI API.
        "min_tokens": n,
        "ignore_eos": True,
        "temperature": 0.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def send_request(client: httpx.AsyncClient, url: str, body: dict) -> RequestResult:
    t0 = time.perf_counter()
    ttft = None
    usage = None
    content_chunks = 0
    try:
        async with client.stream("POST", url, json=body) as resp:
            if resp.status_code != 200:
                text = (await resp.aread()).decode(errors="replace")[:500]
                return RequestResult(ok=False, error=f"HTTP {resp.status_code}: {text}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    if (choice.get("delta") or {}).get("content"):
                        content_chunks += 1
                        if ttft is None:
                            ttft = time.perf_counter() - t0
        latency = time.perf_counter() - t0
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        return RequestResult(ok=False, error=f"{type(e).__name__}: {e}")
    if ttft is None:
        return RequestResult(ok=False, error="no content received")
    return RequestResult(
        ok=True,
        ttft_s=ttft,
        latency_s=latency,
        prompt_tokens=usage.get("prompt_tokens") if usage else None,
        # A chunk can carry several tokens: trust the server's count when it gives one.
        output_tokens=usage.get("completion_tokens") if usage else content_chunks,
    )


async def run_load(
    base_url: str,
    model: str,
    prompts: list[dict],
    concurrency: int,
    timeout_s: float = 600.0,
    seed: int = 0,
) -> tuple[list[RequestResult], float]:
    """Send all `prompts` with `concurrency` closed-loop workers. Returns the results and the wall time."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    queue: asyncio.Queue[dict] = asyncio.Queue()
    for p in prompts:
        queue.put_nowait(p)
    results: list[RequestResult] = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), limits=limits) as client:

        async def worker() -> None:
            while True:
                try:
                    p = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results.append(await send_request(client, url, request_body(model, p, seed)))

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        duration = time.perf_counter() - t0
    return results, duration


def _pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def summarize(results: list[RequestResult], duration_s: float, expected_output_tokens: int | None = None) -> dict:
    ok = [r for r in results if r.ok]
    ttft = [r.ttft_s for r in ok]
    tpot = [r.tpot_s for r in ok if r.tpot_s is not None]
    lat = [r.latency_s for r in ok]
    out_tokens = sum(r.output_tokens or 0 for r in ok)
    prompt_tokens = [r.prompt_tokens for r in ok if r.prompt_tokens is not None]
    return {
        "num_requests": len(results),
        "num_errors": len(results) - len(ok),
        "errors_sample": sorted({r.error for r in results if not r.ok})[:3],
        # Requests whose output length differs from the requested one: the comparison would not be fair.
        "length_mismatches": (
            sum(1 for r in ok if r.output_tokens != expected_output_tokens) if expected_output_tokens else None
        ),
        "duration_s": duration_s,
        "ttft_p50_s": _pct(ttft, 50),
        "ttft_p99_s": _pct(ttft, 99),
        "tpot_p50_s": _pct(tpot, 50),
        "tpot_p99_s": _pct(tpot, 99),
        "latency_p50_s": _pct(lat, 50),
        "latency_p99_s": _pct(lat, 99),
        "output_tokens_total": out_tokens,
        "output_tokens_per_s": out_tokens / duration_s if duration_s > 0 else None,
        "requests_per_s": len(ok) / duration_s if duration_s > 0 else None,
        "prompt_tokens_mean": float(np.mean(prompt_tokens)) if prompt_tokens else None,
    }
