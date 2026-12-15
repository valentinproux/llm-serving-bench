import json

from bench.config import ServerConfig
from bench.server import Server, vllm_command


def test_vllm_command_baseline():
    cmd = vllm_command(ServerConfig(id="q", model="Qwen/Qwen2.5-1.5B-Instruct"), 8000)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen2.5-1.5B-Instruct"]
    assert "--no-enable-prefix-caching" in cmd
    assert cmd[cmd.index("--dtype") + 1] == "half"
    assert cmd[cmd.index("--served-model-name") + 1] == "q"
    assert "--quantization" not in cmd and "--speculative-config" not in cmd


def test_vllm_command_options():
    cfg = ServerConfig(
        id="q",
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization="awq",
        tensor_parallel_size=2,
        enable_prefix_caching=True,
        speculative_model="Qwen/Qwen2.5-0.5B-Instruct",
        num_speculative_tokens=4,
        extra_args=("--enforce-eager",),
    )
    cmd = vllm_command(cfg, 8001)
    assert "--enable-prefix-caching" in cmd
    assert cmd[cmd.index("--quantization") + 1] == "awq"
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec == {"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}
    assert cmd[-1] == "--enforce-eager"


def test_fake_server_process_starts_and_stops(tmp_path):
    from tests.conftest import free_port

    srv = Server(ServerConfig(id="f", model="none", engine="fake"), free_port(), tmp_path / "s.log", 30)
    with srv:
        assert srv.proc.poll() is None
    assert srv.proc.poll() is not None


def test_compat_smoke_reports_success_and_failure(tmp_path):
    from bench.compat import smoke
    from tests.conftest import free_port

    ok = smoke(ServerConfig(id="f", model="none", engine="fake"), free_port(), tmp_path, 30)
    assert ok["ok"] and ok["output_tokens"] == 32
    bad = smoke(ServerConfig(id="b", model="none", engine="fake", extra_args=("--nope",)), free_port(), tmp_path, 30)
    assert not bad["ok"] and bad["stage"] == "start"


def test_vllm_command_ngram():
    cfg = ServerConfig(
        id="q",
        model="Qwen/Qwen2.5-7B-Instruct",
        tensor_parallel_size=2,
        speculative_method="ngram",
        num_speculative_tokens=4,
        prompt_lookup_max=4,
        prompt_lookup_min=2,
    )
    cmd = vllm_command(cfg, 8000)
    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec == {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}


def test_server_counters_parsing():
    from bench.server_metrics import delta, parse_counters

    text = """# HELP vllm:spec_decode_num_accepted_tokens_total accepted
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="q"} 30.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="q"} 80.0
vllm:prefix_cache_hits_total{engine="0"} 16.0
vllm:prefix_cache_hits_created{engine="0"} 1.7e9
vllm:generation_tokens_total{engine="0"} 999.0
"""
    c = parse_counters(text)
    assert c == {
        "vllm:spec_decode_num_accepted_tokens_total": 30.0,
        "vllm:spec_decode_num_draft_tokens_total": 80.0,
        "vllm:prefix_cache_hits_total": 16.0,
    }
    after = {**c, "vllm:spec_decode_num_accepted_tokens_total": 50.0}
    assert delta(c, after)["vllm:spec_decode_num_accepted_tokens_total"] == 20.0
    assert delta(None, after) is None
