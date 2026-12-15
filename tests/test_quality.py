import json

from bench import quality


def test_sample_is_seeded_and_sized():
    a = quality.sample_indices("gsm8k", seed=0)
    assert a == quality.sample_indices("gsm8k", seed=0)
    assert len(a) == len(set(a)) == 250 and max(a) < 1319
    assert a != quality.sample_indices("gsm8k", seed=1)


def test_lm_eval_command(tmp_path):
    cmd = quality.lm_eval_command("q7-awq", "Qwen/Qwen2.5-7B-Instruct-AWQ", "http://127.0.0.1:8000/", "gsm8k", tmp_path)
    args = cmd[cmd.index("--model_args") + 1]
    assert "base_url=http://127.0.0.1:8000/v1/completions" in args and "model=q7-awq" in args
    assert json.loads(cmd[cmd.index("--samples") + 1]) == {"gsm8k": quality.sample_indices("gsm8k")}
