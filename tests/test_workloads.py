import random

from bench import workloads
from tests.conftest import WordTokenizer

_rng = random.Random(0)
CORPUS = " ".join(f"word{_rng.randrange(5000)}" for _ in range(50_000))


def test_lengths_and_determinism(tmp_path):
    for spec in workloads.WORKLOADS.values():
        rows = workloads.generate(spec, 20, seed=0, corpus=CORPUS, tok=WordTokenizer())
        again = workloads.generate(spec, 20, seed=0, corpus=CORPUS, tok=WordTokenizer())
        assert rows == again
        target = spec.input_tokens + spec.shared_prefix_tokens
        for r in rows:
            assert r["max_tokens"] == spec.output_tokens
            assert abs(r["content_tokens"] - target) <= 2
        assert len({r["messages"][-1]["content"] for r in rows}) == 20  # distinct prompts


def test_shared_prefix_is_shared():
    spec = workloads.WORKLOADS["shared_prefix"]
    rows = workloads.generate(spec, 10, seed=0, corpus=CORPUS, tok=WordTokenizer())
    assert len({r["messages"][0]["content"] for r in rows}) == 1
    assert rows[0]["messages"][0]["role"] == "system"


def test_write_load_roundtrip_is_reproducible(tmp_path):
    rows = workloads.generate(workloads.WORKLOADS["chat"], 5, 0, CORPUS, WordTokenizer())
    p1, p2 = tmp_path / "a" / "chat.jsonl.gz", tmp_path / "b" / "chat.jsonl.gz"
    workloads.write(rows, p1)
    workloads.write(rows, p2)
    assert p1.read_bytes() == p2.read_bytes()
    assert workloads.load(tmp_path / "a", "chat") == rows
