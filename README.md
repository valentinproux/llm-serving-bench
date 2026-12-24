# LLM serving bench

What actually matters when serving an open LLM on a low-cost GPU: latency, throughput, cost per million tokens
and quality, measured on NVIDIA T4 GPUs with vLLM, quantization, prefix caching and speculative decoding.

Status: speed of the three fp16 model sizes and quality of five variants are measured. Speed of the 4-bit
models, prefix caching, speculative decoding and cost are still to come.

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

Qwen2.5-Instruct 1.5B, 3B and 7B, served by vLLM 0.33.0 on Kaggle's T4 GPUs. The 1.5B, the 3B and the 4-bit 7B
run on one GPU; the 7B in fp16 does not fit on one T4 and uses two (`tp2`).

![Latency against throughput, chat workload](figures/latency_throughput_chat.png)

What the measurements show so far:

- **4-bit AWQ shows no measurable quality loss on the 7B**: +1.2 ± 3.4 points on GSM8K and +1.4 ± 1.5 on MMLU
  against fp16, on the same questions. GPTQ loses 1.9 ± 1.6 points on MMLU; its gap on GSM8K (-3.6 ± 4.1) is within
  the noise.
- **Model size costs more than quantization**: the 3B in fp16 is 11.2 ± 4.9 points below the 7B on GSM8K.
- **Serving many requests at once is where vLLM pays off**: on `chat` with 16 concurrent requests, the 1.5B gives
  635 tokens/s, against 33 for a plain `transformers` loop that handles one request at a time.
- **Long prompts cap throughput**: from 1 to 64 concurrent requests, the 1.5B goes from 55 to 1,139 tokens/s on
  `chat` but only from 31 to 63 on `rag`, where the p99 latency reaches 120 s.
- **A lightly loaded T4 can be slower**: the 7B needs 82 ms per token with one request and 37 ms with four. The
  cards hit their power cap and lower their clocks; see [the GPU logs](docs/compatibilite.md) (in French).

<!-- results:start -->
### Quality

| Task | Server | Questions | Score (%) | Difference with qwen7b-fp16-tp2 (points) |
|---|---|---|---|---|
| gsm8k | qwen1.5b-fp16 | 250 | 60.0 ± 6.1 | -22.4 ± 6.8 |
| gsm8k | qwen3b-fp16 | 250 | 71.2 ± 5.6 | -11.2 ± 4.9 |
| gsm8k | qwen7b-awq | 250 | 83.6 ± 4.6 | +1.2 ± 3.4 |
| gsm8k | qwen7b-fp16-tp2 | 250 | 82.4 ± 4.7 |  |
| gsm8k | qwen7b-gptq | 250 | 78.8 ± 5.1 | -3.6 ± 4.1 |
| mmlu | qwen1.5b-fp16 | 1140 | 59.4 ± 2.9 | -10.4 ± 2.9 |
| mmlu | qwen3b-fp16 | 1140 | 66.3 ± 2.7 | -3.5 ± 2.7 |
| mmlu | qwen7b-awq | 1140 | 71.2 ± 2.6 | +1.4 ± 1.5 |
| mmlu | qwen7b-fp16-tp2 | 1140 | 69.8 ± 2.7 |  |
| mmlu | qwen7b-gptq | 1140 | 67.9 ± 2.7 | -1.9 ± 1.6 |

### Speed

<details>
<summary>Every measured point (mean of 3 repetitions)</summary>

| Server | Workload | Conc. | Output tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | Latency p99 (s) | CV tok/s |
|---|---|---|---|---|---|---|---|---|
| hf-1.5b-fp16 | chat | 1 | 33.0 | 57.2 | 59.5 | 30.2 | 7.89 | 0.0 % |
| hf-1.5b-fp16 | chat | 16 | 33.0 | 116390.6 | 116901.1 | 30.2 | 124.62 | 0.1 % |
| hf-1.5b-fp16 | rag | 1 | 28.1 | 374.0 | 378.4 | 30.2 | 2.34 | 0.2 % |
| hf-1.5b-fp16 | rag | 16 | 28.2 | 34400.1 | 34599.5 | 30.2 | 36.50 | 0.1 % |
| qwen1.5b-fp16 | batch | 1 | 54.6 | 150.5 | 154.7 | 17.3 | 2.38 | 1.0 % |
| qwen1.5b-fp16 | batch | 4 | 188.8 | 490.7 | 497.5 | 17.5 | 2.72 | 0.2 % |
| qwen1.5b-fp16 | batch | 16 | 414.2 | 1074.0 | 1928.4 | 30.0 | 5.45 | 0.1 % |
| qwen1.5b-fp16 | batch | 64 | 584.9 | 1395.6 | 7859.3 | 97.8 | 20.25 | 0.1 % |
| qwen1.5b-fp16 | chat | 1 | 54.6 | 83.1 | 88.8 | 18.1 | 4.92 | 0.7 % |
| qwen1.5b-fp16 | chat | 4 | 225.6 | 238.1 | 250.1 | 16.9 | 4.55 | 0.0 % |
| qwen1.5b-fp16 | chat | 16 | 635.3 | 573.0 | 855.6 | 23.0 | 6.50 | 0.0 % |
| qwen1.5b-fp16 | chat | 64 | 1138.9 | 1126.1 | 3449.5 | 51.7 | 16.61 | 0.2 % |
| qwen1.5b-fp16 | rag | 1 | 31.4 | 930.1 | 936.6 | 17.6 | 2.05 | 0.0 % |
| qwen1.5b-fp16 | rag | 4 | 51.2 | 2285.8 | 3383.8 | 43.1 | 5.65 | 0.0 % |
| qwen1.5b-fp16 | rag | 16 | 60.3 | 2803.7 | 14202.8 | 224.3 | 28.34 | 0.0 % |
| qwen1.5b-fp16 | rag | 64 | 63.2 | 3938.2 | 59290.4 | 961.2 | 119.65 | 0.1 % |
| qwen1.5b-fp16 | shared_prefix | 1 | 37.6 | 619.6 | 631.9 | 17.2 | 1.71 | 0.1 % |
| qwen1.5b-fp16 | shared_prefix | 4 | 69.3 | 1568.3 | 2365.4 | 33.9 | 4.16 | 0.2 % |
| qwen1.5b-fp16 | shared_prefix | 16 | 85.3 | 2463.4 | 10047.1 | 149.0 | 19.08 | 0.0 % |
| qwen1.5b-fp16 | shared_prefix | 64 | 90.4 | 3366.6 | 40062.3 | 664.1 | 81.57 | 0.0 % |
| qwen3b-fp16 | batch | 1 | 23.7 | 244.8 | 250.0 | 40.8 | 5.49 | 1.0 % |
| qwen3b-fp16 | batch | 4 | 102.9 | 849.2 | 862.4 | 32.5 | 4.99 | 0.2 % |
| qwen3b-fp16 | batch | 16 | 239.9 | 1885.8 | 3173.0 | 52.3 | 9.31 | 0.0 % |
| qwen3b-fp16 | batch | 64 | 366.6 | 2202.1 | 12699.4 | 156.2 | 32.35 | 0.0 % |
| qwen3b-fp16 | chat | 1 | 23.0 | 145.2 | 151.3 | 42.9 | 11.32 | 0.2 % |
| qwen3b-fp16 | chat | 4 | 121.1 | 431.2 | 450.6 | 31.5 | 8.47 | 0.1 % |
| qwen3b-fp16 | chat | 16 | 351.7 | 1372.2 | 1666.8 | 40.1 | 11.71 | 0.2 % |
| qwen3b-fp16 | chat | 64 | 672.3 | 2189.4 | 6729.4 | 86.6 | 28.80 | 0.1 % |
| qwen3b-fp16 | rag | 1 | 18.0 | 1478.1 | 1490.0 | 33.0 | 3.60 | 0.0 % |
| qwen3b-fp16 | rag | 4 | 31.2 | 3658.1 | 5399.7 | 72.2 | 9.22 | 0.0 % |
| qwen3b-fp16 | rag | 16 | 38.3 | 4384.5 | 22461.0 | 351.9 | 44.63 | 0.0 % |
| qwen3b-fp16 | rag | 64 | 42.1 | 5852.4 | 91330.4 | 1432.3 | 181.39 | 0.0 % |
| qwen3b-fp16 | shared_prefix | 1 | 20.5 | 994.0 | 1000.3 | 33.9 | 3.17 | 0.4 % |
| qwen3b-fp16 | shared_prefix | 4 | 41.7 | 2503.5 | 3691.1 | 57.1 | 6.79 | 0.1 % |
| qwen3b-fp16 | shared_prefix | 16 | 54.3 | 3803.8 | 15684.7 | 234.8 | 29.93 | 0.1 % |
| qwen3b-fp16 | shared_prefix | 64 | 57.2 | 5357.3 | 63329.2 | 1049.0 | 129.16 | 0.1 % |
| qwen7b-fp16-tp2 | batch | 1 | 11.4 | 358.5 | 389.5 | 86.2 | 13.43 | 0.3 % |
| qwen7b-fp16-tp2 | batch | 4 | 87.0 | 1119.8 | 1152.4 | 37.5 | 5.92 | 0.1 % |
| qwen7b-fp16-tp2 | batch | 16 | 200.2 | 2344.3 | 4236.4 | 61.6 | 11.32 | 0.3 % |
| qwen7b-fp16-tp2 | batch | 64 | 300.8 | 2988.5 | 16998.0 | 188.0 | 40.82 | 0.1 % |
| qwen7b-fp16-tp2 | chat | 1 | 12.0 | 222.9 | 235.7 | 82.4 | 23.02 | 0.5 % |
| qwen7b-fp16-tp2 | chat | 4 | 102.4 | 557.3 | 624.9 | 37.0 | 10.06 | 0.2 % |
| qwen7b-fp16-tp2 | chat | 16 | 301.1 | 1117.1 | 2010.1 | 48.9 | 13.85 | 0.1 % |
| qwen7b-fp16-tp2 | chat | 64 | 598.7 | 2589.4 | 8078.9 | 96.5 | 32.52 | 0.1 % |
| qwen7b-fp16-tp2 | rag | 1 | 16.0 | 1462.0 | 1499.2 | 40.2 | 4.07 | 0.2 % |
| qwen7b-fp16-tp2 | rag | 4 | 30.5 | 2903.6 | 5400.6 | 86.5 | 9.89 | 0.0 % |
| qwen7b-fp16-tp2 | rag | 16 | 38.1 | 4407.5 | 22356.0 | 354.2 | 44.70 | 0.2 % |
| qwen7b-fp16-tp2 | rag | 64 | 40.1 | 6212.1 | 93770.5 | 1512.3 | 188.93 | 0.0 % |
| qwen7b-fp16-tp2 | shared_prefix | 1 | 16.3 | 1160.5 | 1177.2 | 43.6 | 4.01 | 0.5 % |
| qwen7b-fp16-tp2 | shared_prefix | 4 | 36.4 | 2312.3 | 4092.6 | 75.5 | 7.93 | 0.1 % |
| qwen7b-fp16-tp2 | shared_prefix | 16 | 49.9 | 4019.1 | 16814.5 | 254.9 | 32.29 | 0.1 % |
| qwen7b-fp16-tp2 | shared_prefix | 64 | 55.3 | 5529.9 | 66357.4 | 1083.3 | 134.09 | 0.0 % |

</details>
<!-- results:end -->

## Limitations

- One GPU type (T4) and one model family (Qwen2.5): the ranking may differ elsewhere.
- Speed at low concurrency changes from one Kaggle machine to another (3B on `chat`, one request: 23.0 then 16.9
  tokens/s), because of the power cap. Variants are only compared within one session.
- Quality is measured on subsets, with a fixed seed: 250 GSM8K questions (5-shot) and 1,140 MMLU questions
  (zero-shot, 20 per subject). The ± values are 95 % intervals. The scores are not meant to be compared with
  published ones, which use other settings.
