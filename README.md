# LLM serving bench

What actually matters when serving an open LLM on a low-cost GPU: latency, throughput, cost per million tokens
and quality, measured on NVIDIA T4 GPUs with vLLM, quantization, prefix caching and speculative decoding.

Work in progress: the benchmark harness is ready and tested against a fake server; GPU measurements on Kaggle
come next.

## How it works

| Piece | Role |
| --- | --- |
| `configs/*.yaml` | one file per series: servers to start, workloads, concurrency levels, repetitions |
| `workloads/` | fixed prompts cut from WikiText-103, seed 0, lengths measured with the Qwen2.5 tokenizer |
| `src/bench/client.py` | async streaming client: time to first token, time per output token, throughput |
| `src/bench/server.py` | starts and stops `vllm serve` with a given configuration |
| `src/bench/run.py` | runs a series, one JSON line per point, resumes after an interruption |
| `src/bench/quality.py` | GSM8K and MMLU scores of each configuration as served, with lm-evaluation-harness |
| `src/bench/analyze.py` | tables and figures from `results/` |
| `src/bench/fake_server.py` | OpenAI-compatible server with known timings, for tests without a GPU |

Measurement protocol: closed-loop load (N workers, each sends its next request when the previous one is done),
warmup before every point, 3 repetitions, fixed output length (`min_tokens` = `max_tokens`, `ignore_eos`),
greedy decoding, and no prompt sent twice to the same server, so that prefix caching only helps where prompts
really share a prefix.

| Workload | Input tokens | Output tokens | Imitates |
| --- | --- | --- | --- |
| `chat` | 256 | 256 | conversational assistant |
| `rag` | 2,000 | 64 | question over retrieved documents |
| `batch` | 512 | 128 | bulk offline processing |
| `shared_prefix` | 1,500 shared + 100 | 64 | same system prompt for every request |

## Usage

```bash
uv sync                                               # Python 3.12, dev tools
uv run pytest                                         # tests against the fake server
uv run python -m bench.run configs/dry_run.yaml       # full dry run on a laptop
uv run python -m bench.run configs/pilot.yaml --list  # points still to measure
uv run python -m bench.analyze                        # figures/ and the table below
uv run --extra workloads python -m bench.workloads    # regenerate workloads/ (byte-identical)
```

## Results

<!-- results:start -->
No GPU measurements yet.
<!-- results:end -->

## Limitations

To be written with the results: one GPU type (T4), one model family (Qwen2.5).
