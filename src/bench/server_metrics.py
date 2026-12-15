"""Counters from the server's Prometheus endpoint (/metrics), read before and after a measured load.

Two families explain the options measured in stage 5:
- speculative decoding: proposed (draft) tokens and accepted tokens, hence the acceptance rate;
- prefix caching: queried and hit tokens, hence the cache hit rate.
Metric names change between vLLM versions, so every counter whose name contains one of the patterns is kept,
summed over its labels. A server without /metrics (the fake one) gives None.
"""

from __future__ import annotations

import httpx

PATTERNS = ("spec_decode", "prefix_cache")


def parse_counters(text: str, patterns: tuple[str, ...] = PATTERNS) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_labels, _, value = line.rpartition(" ")
        name = name_labels.split("{", 1)[0]
        if not name.endswith("_total") or not any(p in name for p in patterns):
            continue
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def scrape(base_url: str) -> dict[str, float] | None:
    try:
        r = httpx.get(base_url.rstrip("/") + "/metrics", timeout=10)
    except httpx.HTTPError:
        return None
    return parse_counters(r.text) if r.status_code == 200 else None


def delta(before: dict[str, float] | None, after: dict[str, float] | None) -> dict[str, float] | None:
    if before is None or after is None:
        return None
    return {k: after[k] - before.get(k, 0.0) for k in sorted(after)}
