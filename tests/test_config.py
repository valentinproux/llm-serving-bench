import pytest

from bench.config import ServerConfig, expand, load_series, point_key, prompts_needed


def test_load_dry_run_config():
    s = load_series("configs/dry_run.yaml")
    assert [x.id for x in s.servers] == ["fake-fast", "fake-slow"]
    assert all(x.engine == "fake" for x in s.servers)  # server_defaults are applied
    assert s.num_requests(1) == 16 and s.num_requests(16) == 32


def test_pilot_config_is_valid():
    s = load_series("configs/pilot.yaml")
    assert len(expand(s)) == 1 * 1 * 2 * 3


def test_prompt_slices_are_disjoint_per_server_and_workload():
    s = load_series("configs/dry_run.yaml")
    pts = expand(s)
    for sid in {p.server.id for p in pts}:
        for wl in s.workloads:
            spans = sorted(
                (p.prompt_start, p.prompt_start + s.warmup_requests + s.num_requests(p.concurrency))
                for p in pts
                if p.server.id == sid and p.workload == wl
            )
            assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
            assert spans[-1][1] == prompts_needed(s)


def test_keys_are_stable_and_distinct():
    a = ServerConfig(id="x", model="m")
    assert point_key(a, "chat", 1, 0) == point_key(ServerConfig(id="x", model="m"), "chat", 1, 0)
    keys = {p.key for p in expand(load_series("configs/dry_run.yaml"))}
    assert len(keys) == 2 * 2 * 3 * 3
    # Any change to the server configuration gives new keys: old results are never mistaken for new ones.
    assert point_key(a, "chat", 1, 0) != point_key(ServerConfig(id="x", model="m", seed=1), "chat", 1, 0)


def test_invalid_server_configs():
    with pytest.raises(ValueError):
        ServerConfig(id="x", model="m", engine="tgi")
    with pytest.raises(ValueError):
        ServerConfig(id="x", model="m", speculative_model="draft")


def test_ngram_config_validation():
    ok = ServerConfig(
        id="x",
        model="m",
        speculative_method="ngram",
        num_speculative_tokens=4,
        prompt_lookup_max=4,
        prompt_lookup_min=2,
    )
    assert ok.speculative
    with pytest.raises(ValueError):
        ServerConfig(id="x", model="m", speculative_method="ngram", num_speculative_tokens=4)
    with pytest.raises(ValueError):
        ServerConfig(id="x", model="m", prompt_lookup_max=4)


def test_pilot_keys_unchanged_by_later_fields():
    # The pilot results were written before speculative_method existed: their keys must still match.
    import json
    from pathlib import Path

    rows = [json.loads(x) for x in Path("results/pilot/results.jsonl").read_text().splitlines()]
    assert {r["key"] for r in rows} == {p.key for p in expand(load_series("configs/pilot.yaml"))}
