import asyncio

import pytest

from bench import client


def prompt(n_out=20):
    return {"messages": [{"role": "user", "content": "one two three"}], "max_tokens": n_out}


def test_measures_known_timings(fake_server):
    ttft, token = 0.10, 0.01
    url = fake_server(ttft=ttft, token=token)
    results, duration = asyncio.run(client.run_load(url, "fake-model", [prompt(21)] * 3, concurrency=1))
    assert all(r.ok for r in results)
    for r in results:
        assert r.output_tokens == 21
        assert r.prompt_tokens == 3
        # The role-only first chunk must not count as the first token.
        assert ttft <= r.ttft_s < ttft + 0.05
        assert token * 0.9 <= r.tpot_s < token + 0.01
        assert r.latency_s == pytest.approx(ttft + 20 * token, abs=0.06)
    s = client.summarize(results, duration, expected_output_tokens=21)
    assert s["num_errors"] == 0 and s["length_mismatches"] == 0
    assert s["output_tokens_per_s"] == pytest.approx(63 / duration)


def test_concurrency_raises_throughput(fake_server):
    # The fake server has no compute limit: 8 workers should be close to 8 times faster than 1.
    url = fake_server(ttft=0.02, token=0.002)
    prompts = [prompt(20)] * 16
    _, d1 = asyncio.run(client.run_load(url, "fake-model", prompts, concurrency=1))
    _, d8 = asyncio.run(client.run_load(url, "fake-model", prompts, concurrency=8))
    assert d1 / d8 > 4


def test_errors_are_counted_not_raised(fake_server):
    url = fake_server(fail_every=3)
    results, duration = asyncio.run(client.run_load(url, "fake-model", [prompt(5)] * 9, concurrency=1))
    s = client.summarize(results, duration, expected_output_tokens=5)
    assert s["num_requests"] == 9 and s["num_errors"] == 3
    assert "HTTP 500" in s["errors_sample"][0]


def test_unreachable_server_gives_errors():
    results, _ = asyncio.run(client.run_load("http://127.0.0.1:9", "m", [prompt(5)] * 2, 1, timeout_s=2))
    assert not any(r.ok for r in results)


def test_request_body_fixes_output_length():
    body = client.request_body("m", prompt(64), seed=3)
    assert body["max_tokens"] == body["min_tokens"] == 64
    assert body["ignore_eos"] is True and body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
