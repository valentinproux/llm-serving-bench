"""End to end on the fake server: run a small series, resume after a cut, analyze."""

import json

import pytest
import yaml

from bench import analyze, workloads
from bench.config import load_series, prompts_needed
from bench.run import done_keys, run_series
from tests.conftest import WordTokenizer, free_port

CORPUS = " ".join(f"word{i % 991}" for i in range(20_000))


@pytest.fixture
def series(tmp_path):
    cfg = {
        "name": "e2e",
        "output": str(tmp_path / "results" / "e2e.jsonl"),
        "repetitions": 2,
        "warmup_requests": 2,
        "min_requests": 4,
        "requests_per_concurrency": 2,
        "workloads": ["chat", "batch"],
        "concurrency": [1, 4],
        "port": free_port(),
        "workloads_dir": str(tmp_path / "workloads"),
        "server_start_timeout_s": 30,
        "server_defaults": {"engine": "fake", "model": "none", "fake_token_s": 0.0005},
        "servers": [{"id": "fast", "fake_ttft_s": 0.005}, {"id": "slow", "fake_ttft_s": 0.03}],
    }
    path = tmp_path / "series.yaml"
    path.write_text(yaml.safe_dump(cfg))
    s = load_series(path)
    for name in s.workloads:
        spec = workloads.WORKLOADS[name]
        # Short outputs keep the test fast.
        spec = workloads.WorkloadSpec(name, 30, 8)
        rows = workloads.generate(spec, prompts_needed(s), 0, CORPUS, WordTokenizer())
        workloads.write(rows, workloads.workload_path(s.workloads_dir, name))
    return s


def test_run_resume_analyze(series, tmp_path):
    logs = []
    assert run_series(series, log=logs.append) == 16
    rows = [json.loads(x) for x in series.output.read_text().splitlines()]
    assert len(rows) == 16 and len(done_keys(series.output)) == 16
    r = rows[0]
    for field in (
        "ttft_p50_s",
        "ttft_p99_s",
        "tpot_p50_s",
        "tpot_p99_s",
        "latency_p50_s",
        "latency_p99_s",
        "output_tokens_per_s",
        "requests_per_s",
        "gpu_memory_used_mib",
        "versions",
        "timestamp",
        "server",
        "concurrency",
        "repetition",
        "workload",
    ):
        assert field in r
    assert all(x["num_errors"] == 0 and x["length_mismatches"] == 0 for x in rows)
    assert {x["num_requests"] for x in rows} == {4, 8}

    # Nothing left to do: no server is started again.
    assert run_series(series, log=logs.append) == 0

    # A session cut while writing leaves a partial last line: that point alone is measured again.
    lines = series.output.read_text().splitlines()
    series.output.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20])
    assert run_series(series, log=logs.append) == 1

    agg = analyze.aggregate(analyze.load_rows(series.output.parent), gpu_hourly=0.5)
    assert len(agg) == 2 * 2 * 2
    fast = next(a for a in agg if a["server_id"] == "fast" and a["concurrency"] == 1)
    slow = next(a for a in agg if a["server_id"] == "slow" and a["concurrency"] == 1)
    assert fast["ttft_p50_s"] < slow["ttft_p50_s"]
    assert fast["cost_per_m_tokens_eur"] == pytest.approx(0.5 / (fast["output_tokens_per_s"] * 3600) * 1e6)

    figs = analyze.plot_latency_throughput(agg, tmp_path)
    assert {p.name for p in figs} == {"latency_throughput_chat.png", "latency_throughput_batch.png"}


def test_server_that_fails_to_start_is_logged_and_skipped(series):
    bad = series.servers[0].__class__(id="broken", model="none", engine="fake", extra_args=("--no-such-flag",))
    s = series.__class__(**{**series.__dict__, "servers": (bad, series.servers[1])})
    assert run_series(s, log=lambda _: None) == 8
    err = json.loads(s.output.with_name("e2e.errors.jsonl").read_text())
    assert err["server_id"] == "broken" and "exited with code" in err["error"]


def test_too_few_prompts_is_an_error(series):
    s = series.__class__(**{**series.__dict__, "repetitions": 50})
    with pytest.raises(ValueError, match="prompts"):
        run_series(s, log=lambda _: None)


def test_pilot_and_dry_run_are_left_out(tmp_path):
    row = {"output_tokens_per_s": 1.0}
    (tmp_path / "a.jsonl").write_text(
        "\n".join(json.dumps({**row, "key": s, "series": s}) for s in ("pilot", "dry_run", "fp16_small", "fp16_small"))
    )
    assert [r["series"] for r in analyze.load_rows(tmp_path)] == ["fp16_small"]
    assert len(analyze.load_rows(tmp_path, exclude_series=())) == 3


def test_pareto_front():
    pts = [(1.0, 0.5), (2.0, 0.4), (3.0, 0.8), (0.5, 0.2), (3.0, 0.7)]
    assert analyze.pareto_front(pts) == [3, 0, 2]


def test_quality_cost_and_readme(tmp_path):
    aggs = [
        {"server_id": "a", "workload": "batch", "concurrency": c, "num_gpus": 1, "cost_per_m_tokens_eur": cost}
        for c, cost in ((1, 2.0), (16, 0.3))
    ]
    pts = analyze.quality_cost_points(aggs, {"a": {"gsm8k": 0.7}, "b": {"gsm8k": 0.9}}, "gsm8k", "batch")
    assert pts == [{"server_id": "a", "cost": 0.3, "quality": 0.7, "concurrency": 16, "num_gpus": 1}]
    assert analyze.plot_quality_cost(pts, "gsm8k", "batch", tmp_path, questions=250).exists()

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{analyze.README_START}\nold\n{analyze.README_END}\nend\n")
    assert analyze.update_readme(readme, "| new |")
    assert readme.read_text() == f"intro\n{analyze.README_START}\n| new |\n{analyze.README_END}\nend\n"


def test_cost_formula():
    # 0.50 EUR/h, 1000 tok/s: 3.6M tokens per hour, so 0.139 EUR per million; two GPUs cost twice as much.
    assert analyze.cost_per_million(1000, 1, 0.5) == pytest.approx(0.5 / 3.6)
    assert analyze.cost_per_million(1000, 2, 0.5) == pytest.approx(1.0 / 3.6)
    assert analyze.cost_per_million(1000, 1, None) is None


def test_readme_block_shows_quality_and_hides_an_empty_cost_column():
    agg = dict.fromkeys(
        ("output_tokens_per_s", "ttft_p50_s", "ttft_p99_s", "tpot_p50_s", "latency_p99_s", "tps_cv"), 0.01
    ) | {"server_id": "a", "workload": "chat", "concurrency": 1, "cost_per_m_tokens_eur": None}
    for cost, columns in ((None, 9), (0.5, 10)):
        lines = analyze.markdown_table([agg | {"cost_per_m_tokens_eur": cost}]).splitlines()
        assert {line.count("|") - 1 for line in lines} == {columns}
        assert ("Cost" in lines[0]) == (cost is not None)
    assert analyze.readme_block("| speed |", None).startswith("### Speed")
    assert analyze.readme_block("| speed |", "| quality |").startswith("### Quality\n\n| quality |")
