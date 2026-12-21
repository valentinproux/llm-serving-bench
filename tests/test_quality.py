import json
import sys
from pathlib import Path

import pytest

from bench import analyze, quality
from bench.config import ServerConfig, load_series

CFG = ServerConfig(id="q7-awq", model="Qwen/Qwen2.5-7B-Instruct-AWQ", engine="vllm", quantization="awq")

# Stand-in for lm_eval: writes per-question files in its layout. Question ids divisible by 4 are wrong.
FAKE_LM_EVAL = """#!{python}
import json, sys
from pathlib import Path
arg = lambda name: sys.argv[sys.argv.index(name) + 1]
out = Path(arg("--output_path")) / "model"
out.mkdir()
for task, ids in json.loads(arg("--samples")).items():
    with open(out / f"samples_{{task}}_2026-12-21T00-00-00.000.jsonl", "w") as f:
        for i in ids:
            ok = float(i % 4 != 0)
            if task == "gsm8k":
                for name in ("strict-match", "flexible-extract"):
                    f.write(json.dumps({{"doc_id": i, "filter": name, "exact_match": ok}}) + "\\n")
            else:
                f.write(json.dumps({{"doc_id": i, "filter": "none", "acc": ok}}) + "\\n")
print({message!r})
"""


@pytest.fixture
def fake_lm_eval(tmp_path):
    def make(message=""):
        path = tmp_path / "lm_eval"
        path.write_text(FAKE_LM_EVAL.format(python=sys.executable, message=message))
        path.chmod(0o755)
        return str(path)

    return make


def test_samples_are_seeded_and_sized():
    a = quality.sample_indices("gsm8k")["gsm8k"]
    assert a == quality.sample_indices("gsm8k")["gsm8k"] != quality.sample_indices("gsm8k", seed=1)["gsm8k"]
    assert len(set(a)) == 250 and max(a) < 1319
    m = quality.sample_indices("mmlu")
    assert len(m) == 57 and all(len(set(v)) == 20 for v in m.values())
    assert all(max(v) < quality.MMLU_SIZES[k.removeprefix("mmlu_")] for k, v in m.items())


def test_command_does_not_cut_prompts_or_answers(tmp_path):
    cmd = quality.lm_eval_command(CFG, "http://127.0.0.1:8000/", "gsm8k", tmp_path)
    args = cmd[cmd.index("--model_args") + 1].split(",")
    assert "base_url=http://127.0.0.1:8000/v1/completions" in args and "model=q7-awq" in args
    assert "max_length=4096" in args and "max_gen_toks=512" in args
    assert "--apply_chat_template" in cmd


def test_evaluate_and_paired_table(tmp_path, fake_lm_eval):
    rows = []
    for sid in ("qwen7b-fp16-tp2", "q7-awq"):
        cfg = ServerConfig(id=sid, model="m", engine="fake")
        rows += [quality.evaluate(cfg, "http://x", t, tmp_path, 0, fake_lm_eval()) for t in quality.TASKS]
    ids = quality.sample_indices("gsm8k")["gsm8k"]
    assert rows[0]["score"] == sum(i % 4 != 0 for i in ids) / 250 and rows[0]["n"] == 250
    assert rows[1]["task"] == "mmlu" and rows[1]["n"] == 1140
    (tmp_path / "quality" / "quality.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    # Make the variant wrong on five questions the reference gets right.
    path = tmp_path / "quality" / "answers" / "q7-awq_gsm8k.json"
    answers = json.loads(path.read_text())
    for q in [q for q, ok in answers["flexible-extract"].items() if ok][:5]:
        answers["flexible-extract"][q] = 0
    path.write_text(json.dumps(answers))
    table = analyze.quality_table(tmp_path)
    assert "-2.0 ± 1.7" in table and "+0.0 ± 0.0" in table


def test_truncated_prompts_are_an_error(tmp_path, fake_lm_eval):
    with pytest.raises(RuntimeError, match="truncated"):
        quality.evaluate(CFG, "http://x", "gsm8k", tmp_path, 0, fake_lm_eval("They were left truncated."))


def test_run_quality_resumes(tmp_path, fake_lm_eval, monkeypatch):
    from dataclasses import replace

    starts = []

    class NoServer:
        base_url = "http://x"

        def __init__(self, cfg, *a):
            self.cfg = cfg

        def start(self):
            starts.append(self.cfg.id)

        def stop(self):
            pass

    monkeypatch.setattr(quality, "Server", NoServer)
    series = replace(load_series(Path("configs/quality.yaml")), output=tmp_path / "quality" / "quality.jsonl")
    log = lambda s: None  # noqa: E731
    assert quality.run_quality(series, ("gsm8k",), tmp_path, fake_lm_eval(), log=log) == 0
    assert starts == [s.id for s in series.servers]
    assert quality.run_quality(series, ("gsm8k",), tmp_path, fake_lm_eval(), log=log) == 0
    assert len(starts) == len(series.servers)  # nothing left to do


def test_latest_measurement_of_a_point_wins(tmp_path):
    row = {"key": "k", "output_tokens_per_s": 1.0, "series": "old", "timestamp": "2026-12-16T00:00:00+00:00"}
    new = {**row, "output_tokens_per_s": 2.0, "series": "a_new", "timestamp": "2026-12-22T00:00:00+00:00"}
    (tmp_path / "a.jsonl").write_text(json.dumps(new) + "\n")
    (tmp_path / "b.jsonl").write_text(json.dumps(row) + "\n")
    assert [r["output_tokens_per_s"] for r in analyze.load_rows(tmp_path)] == [2.0]
