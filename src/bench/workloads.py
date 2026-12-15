"""Workloads: fixed-length prompts, generated once with a fixed seed and stored in workloads/.

Prompts are cut from natural text (WikiText-103, Wikipedia articles) rather than random tokens: speculative
decoding and the quality of generated text depend on the input looking like real language.

Lengths are measured with the Qwen2.5 tokenizer (shared by the 0.5B to 7B models). The token counts below are for
the message content; the chat template adds about 20 to 30 tokens, and the server reports the exact prompt length.

    uv run --extra workloads python -m bench.workloads --n 1500
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

TOKENIZER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CORPUS_REPO = "Salesforce/wikitext"
CORPUS_FILES = (
    "wikitext-103-raw-v1/test-00000-of-00001.parquet",
    "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
)


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    input_tokens: int  # target length of the variable content
    output_tokens: int
    shared_prefix_tokens: int = 0  # identical system prompt sent with every request
    description: str = ""


WORKLOADS: dict[str, WorkloadSpec] = {
    w.name: w
    for w in (
        WorkloadSpec("chat", 256, 256, description="conversational assistant"),
        WorkloadSpec("rag", 2000, 64, description="question over retrieved documents"),
        WorkloadSpec("batch", 512, 128, description="bulk offline processing"),
        WorkloadSpec(
            "shared_prefix",
            100,
            64,
            shared_prefix_tokens=1500,
            description="same long system prompt for every request (tests prefix caching)",
        ),
    )
}

# The instruction comes after the document: with prefix caching on, requests then share only the chat template
# header, as they would in a real deployment, and not an artificial common instruction.
TEMPLATES = {
    "chat": "{doc}\n\nWhat do you think about the passage above? Discuss it in detail.",
    "rag": "Documents:\n{doc}\n\nUsing only the documents above, what are the main facts they report?",
    "batch": "{doc}\n\nSummarize the text above.",
    "shared_prefix": "{doc}\n\nExplain how the reference material applies to the text above.",
}
SHARED_PREFIX_TEMPLATE = "You are an assistant that answers using the following reference material.\n\n{doc}"


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


class HFTokenizer:
    """Thin adapter over the `tokenizers` library (no torch needed)."""

    def __init__(self, model: str = TOKENIZER_MODEL) -> None:
        from tokenizers import Tokenizer as _Tok

        self._tok = _Tok.from_pretrained(model)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids)


def load_corpus() -> str:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    lines: list[str] = []
    for f in CORPUS_FILES:
        path = hf_hub_download(CORPUS_REPO, f, repo_type="dataset")
        lines.extend(pq.read_table(path).column("text").to_pylist())
    # Drop empty lines and section headers (" = Title = ").
    return "".join(x for x in lines if x.strip() and not x.strip().startswith("="))


def _window(corpus_ids: list[int], n: int, rng: random.Random, tok: Tokenizer) -> str:
    start = rng.randrange(0, len(corpus_ids) - n)
    return tok.decode(corpus_ids[start : start + n]).strip()


def _fit(template: str, target: int, corpus_ids: list[int], rng: random.Random, tok: Tokenizer) -> str:
    """Fill `template` with a corpus window so that the whole text is close to `target` tokens."""
    overhead = len(tok.encode(template.format(doc="")))
    return template.format(doc=_window(corpus_ids, max(1, target - overhead), rng, tok))


def generate(spec: WorkloadSpec, n: int, seed: int, corpus: str, tok: Tokenizer) -> list[dict]:
    rng = random.Random(f"{spec.name}-{seed}")  # string seeds are stable across Python versions
    corpus_ids = tok.encode(corpus)
    shared = None
    if spec.shared_prefix_tokens:
        shared = _fit(SHARED_PREFIX_TEMPLATE, spec.shared_prefix_tokens, corpus_ids, rng, tok)
    rows = []
    for i in range(n):
        user = _fit(TEMPLATES[spec.name], spec.input_tokens, corpus_ids, rng, tok)
        messages = ([{"role": "system", "content": shared}] if shared else []) + [{"role": "user", "content": user}]
        rows.append(
            {
                "id": f"{spec.name}-{i:05d}",
                "messages": messages,
                "max_tokens": spec.output_tokens,
                "content_tokens": sum(len(tok.encode(m["content"])) for m in messages),
            }
        )
    return rows


def workload_path(directory: str | Path, name: str) -> Path:
    return Path(directory) / f"{name}.jsonl.gz"


def write(rows: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 makes the gzip file byte-for-byte reproducible.
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())


def load(directory: str | Path, name: str) -> list[dict]:
    with gzip.open(workload_path(directory, name), "rt") as f:
        return [json.loads(line) for line in f]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="workloads")
    ap.add_argument("--n", type=int, default=1500, help="prompts per workload")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=list(WORKLOADS))
    args = ap.parse_args(argv)

    tok = HFTokenizer()
    corpus = load_corpus()
    meta = {
        "seed": args.seed,
        "n": args.n,
        "tokenizer": TOKENIZER_MODEL,
        "corpus": {"repo": CORPUS_REPO, "files": list(CORPUS_FILES)},
        "workloads": {},
    }
    for name in args.only:
        spec = WORKLOADS[name]
        rows = generate(spec, args.n, args.seed, corpus, tok)
        write(rows, workload_path(args.out, name))
        lengths = sorted(r["content_tokens"] for r in rows)
        meta["workloads"][name] = {
            **spec.__dict__,
            "content_tokens_min": lengths[0],
            "content_tokens_median": lengths[len(lengths) // 2],
            "content_tokens_max": lengths[-1],
        }
        print(
            f"{name:14} {len(rows)} prompts, content tokens min/median/max "
            f"{lengths[0]}/{lengths[len(lengths) // 2]}/{lengths[-1]}"
        )
    (Path(args.out) / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
