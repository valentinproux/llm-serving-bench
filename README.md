# LLM serving bench

What actually matters when serving an open LLM on a low-cost GPU: latency, throughput, cost per million tokens
and quality, measured on NVIDIA T4 GPUs with vLLM, quantization, prefix caching and speculative decoding.

Status: speed, quality and cost of five variants are measured. Prefix caching and speculative decoding are still to
come.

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

![Quality against cost per million tokens](figures/quality_vs_cost_gsm8k.png)

What the measurements show so far:

- **4-bit AWQ is the cheapest way to serve the 7B**: 21 % cheaper than fp16 on `batch` and 31 % on `chat` with 64
  concurrent requests, on one GPU instead of two. It shows no measurable quality loss: +1.2 ± 3.4 points on GSM8K and
  +1.4 ± 1.5 on MMLU, on the same questions.
- **GPTQ brings nothing more than AWQ here**: same speed within 3 %, and 1.9 ± 1.6 points lost on MMLU.
- **fp16 on two GPUs is faster under heavy load, slower for a single user**: 588 tokens/s against 424 for AWQ on
  `chat` with 64 requests, but 19 against 37 with one.
- **Quantization hardly helps with long prompts**: on `rag` with 64 requests, AWQ is only 6 % cheaper than fp16. With
  one request, the first token takes 2.9 s, against 1.5 s on two GPUs.
- **A smaller model costs more quality than quantization**: the 3B is half the price of the 7B AWQ on `batch`, but
  11.2 ± 4.9 points below the 7B fp16 on GSM8K.
- **Serving many requests at once is where vLLM pays off**: on `chat` with 16 concurrent requests, the 1.5B gives
  635 tokens/s, against 33 for a plain `transformers` loop that handles one request at a time.
- **A lightly loaded T4 can be slower**: in a session that logged the GPUs, the 7B fp16 needed 82 ms per token with
  one request and 37 ms with four. The cards hit their power cap and lower their clocks; see
  [the GPU logs](docs/compatibilite.md).

![Latency against throughput, chat workload](figures/latency_throughput_chat.png)

Cost: 0.575 EUR per hour and per T4, the on-demand price of an [AWS g4dn.xlarge](https://aws.amazon.com/ec2/pricing/on-demand/)
in Paris (0.615 USD, read on 2026-12-25, ECB rate of 2026-12-24), excluding tax, storage and network. Only generated
tokens are counted, on a server that is always busy.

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

| Server | Workload | Conc. | Output tok/s | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | Latency p99 (s) | Cost / 1M tok (EUR) | CV tok/s |
|---|---|---|---|---|---|---|---|---|---|
| hf-1.5b-fp16 | chat | 1 | 33.0 | 57.2 | 59.5 | 30.2 | 7.89 | 4.843 | 0.0 % |
| hf-1.5b-fp16 | chat | 16 | 33.0 | 116390.6 | 116901.1 | 30.2 | 124.62 | 4.839 | 0.1 % |
| hf-1.5b-fp16 | rag | 1 | 28.1 | 374.0 | 378.4 | 30.2 | 2.34 | 5.693 | 0.2 % |
| hf-1.5b-fp16 | rag | 16 | 28.2 | 34400.1 | 34599.5 | 30.2 | 36.50 | 5.668 | 0.1 % |
| qwen1.5b-fp16 | batch | 1 | 54.6 | 150.5 | 154.7 | 17.3 | 2.38 | 2.924 | 1.0 % |
| qwen1.5b-fp16 | batch | 4 | 188.8 | 490.7 | 497.5 | 17.5 | 2.72 | 0.846 | 0.2 % |
| qwen1.5b-fp16 | batch | 16 | 414.2 | 1074.0 | 1928.4 | 30.0 | 5.45 | 0.386 | 0.1 % |
| qwen1.5b-fp16 | batch | 64 | 584.9 | 1395.6 | 7859.3 | 97.8 | 20.25 | 0.273 | 0.1 % |
| qwen1.5b-fp16 | chat | 1 | 54.6 | 83.1 | 88.8 | 18.1 | 4.92 | 2.926 | 0.7 % |
| qwen1.5b-fp16 | chat | 4 | 225.6 | 238.1 | 250.1 | 16.9 | 4.55 | 0.708 | 0.0 % |
| qwen1.5b-fp16 | chat | 16 | 635.3 | 573.0 | 855.6 | 23.0 | 6.50 | 0.251 | 0.0 % |
| qwen1.5b-fp16 | chat | 64 | 1138.9 | 1126.1 | 3449.5 | 51.7 | 16.61 | 0.140 | 0.2 % |
| qwen1.5b-fp16 | rag | 1 | 31.4 | 930.1 | 936.6 | 17.6 | 2.05 | 5.088 | 0.0 % |
| qwen1.5b-fp16 | rag | 4 | 51.2 | 2285.8 | 3383.8 | 43.1 | 5.65 | 3.123 | 0.0 % |
| qwen1.5b-fp16 | rag | 16 | 60.3 | 2803.7 | 14202.8 | 224.3 | 28.34 | 2.651 | 0.0 % |
| qwen1.5b-fp16 | rag | 64 | 63.2 | 3938.2 | 59290.4 | 961.2 | 119.65 | 2.528 | 0.1 % |
| qwen1.5b-fp16 | shared_prefix | 1 | 37.6 | 619.6 | 631.9 | 17.2 | 1.71 | 4.251 | 0.1 % |
| qwen1.5b-fp16 | shared_prefix | 4 | 69.3 | 1568.3 | 2365.4 | 33.9 | 4.16 | 2.305 | 0.2 % |
| qwen1.5b-fp16 | shared_prefix | 16 | 85.3 | 2463.4 | 10047.1 | 149.0 | 19.08 | 1.872 | 0.0 % |
| qwen1.5b-fp16 | shared_prefix | 64 | 90.4 | 3366.6 | 40062.3 | 664.1 | 81.57 | 1.767 | 0.0 % |
| qwen3b-fp16 | batch | 1 | 23.7 | 244.8 | 250.0 | 40.8 | 5.49 | 6.744 | 1.0 % |
| qwen3b-fp16 | batch | 4 | 102.9 | 849.2 | 862.4 | 32.5 | 4.99 | 1.552 | 0.2 % |
| qwen3b-fp16 | batch | 16 | 239.9 | 1885.8 | 3173.0 | 52.3 | 9.31 | 0.666 | 0.0 % |
| qwen3b-fp16 | batch | 64 | 366.6 | 2202.1 | 12699.4 | 156.2 | 32.35 | 0.436 | 0.0 % |
| qwen3b-fp16 | chat | 1 | 23.0 | 145.2 | 151.3 | 42.9 | 11.32 | 6.934 | 0.2 % |
| qwen3b-fp16 | chat | 4 | 121.1 | 431.2 | 450.6 | 31.5 | 8.47 | 1.319 | 0.1 % |
| qwen3b-fp16 | chat | 16 | 351.7 | 1372.2 | 1666.8 | 40.1 | 11.71 | 0.454 | 0.2 % |
| qwen3b-fp16 | chat | 64 | 672.3 | 2189.4 | 6729.4 | 86.6 | 28.80 | 0.238 | 0.1 % |
| qwen3b-fp16 | rag | 1 | 18.0 | 1478.1 | 1490.0 | 33.0 | 3.60 | 8.874 | 0.0 % |
| qwen3b-fp16 | rag | 4 | 31.2 | 3658.1 | 5399.7 | 72.2 | 9.22 | 5.121 | 0.0 % |
| qwen3b-fp16 | rag | 16 | 38.3 | 4384.5 | 22461.0 | 351.9 | 44.63 | 4.166 | 0.0 % |
| qwen3b-fp16 | rag | 64 | 42.1 | 5852.4 | 91330.4 | 1432.3 | 181.39 | 3.793 | 0.0 % |
| qwen3b-fp16 | shared_prefix | 1 | 20.5 | 994.0 | 1000.3 | 33.9 | 3.17 | 7.791 | 0.4 % |
| qwen3b-fp16 | shared_prefix | 4 | 41.7 | 2503.5 | 3691.1 | 57.1 | 6.79 | 3.827 | 0.1 % |
| qwen3b-fp16 | shared_prefix | 16 | 54.3 | 3803.8 | 15684.7 | 234.8 | 29.93 | 2.942 | 0.1 % |
| qwen3b-fp16 | shared_prefix | 64 | 57.2 | 5357.3 | 63329.2 | 1049.0 | 129.16 | 2.793 | 0.1 % |
| qwen7b-awq | batch | 1 | 33.3 | 491.4 | 495.5 | 26.4 | 3.86 | 4.792 | 0.1 % |
| qwen7b-awq | batch | 4 | 90.8 | 1909.7 | 1918.6 | 29.4 | 5.65 | 1.759 | 0.1 % |
| qwen7b-awq | batch | 16 | 154.6 | 4302.2 | 7617.2 | 68.9 | 15.14 | 1.033 | 0.2 % |
| qwen7b-awq | batch | 64 | 184.1 | 5471.6 | 31096.3 | 303.1 | 69.52 | 0.868 | 0.0 % |
| qwen7b-awq | chat | 1 | 37.3 | 248.3 | 253.9 | 25.9 | 6.92 | 4.279 | 0.1 % |
| qwen7b-awq | chat | 4 | 125.3 | 915.6 | 922.3 | 28.5 | 8.20 | 1.274 | 0.0 % |
| qwen7b-awq | chat | 16 | 292.0 | 2956.3 | 3643.5 | 43.4 | 14.26 | 0.547 | 0.2 % |
| qwen7b-awq | chat | 64 | 424.2 | 4878.7 | 14631.1 | 132.2 | 48.35 | 0.377 | 0.0 % |
| qwen7b-awq | rag | 1 | 13.8 | 2855.5 | 2865.6 | 28.5 | 4.66 | 11.601 | 0.0 % |
| qwen7b-awq | rag | 4 | 18.7 | 7118.4 | 10497.8 | 104.1 | 15.65 | 8.536 | 0.0 % |
| qwen7b-awq | rag | 16 | 20.5 | 8637.8 | 43926.1 | 653.8 | 85.12 | 7.791 | 0.0 % |
| qwen7b-awq | rag | 64 | 20.8 | 35793.5 | 185525.4 | 2544.0 | 345.85 | 7.687 | 0.0 % |
| qwen7b-fp16-tp2 | batch | 1 | 18.0 | 343.3 | 391.0 | 53.2 | 7.48 | 17.704 | 0.2 % |
| qwen7b-fp16-tp2 | batch | 4 | 87.8 | 1162.3 | 1188.5 | 36.7 | 5.85 | 3.639 | 0.2 % |
| qwen7b-fp16-tp2 | batch | 16 | 199.0 | 2415.5 | 4413.6 | 61.1 | 11.44 | 1.606 | 0.1 % |
| qwen7b-fp16-tp2 | batch | 64 | 290.6 | 3136.2 | 17780.3 | 194.4 | 42.50 | 1.099 | 0.2 % |
| qwen7b-fp16-tp2 | chat | 1 | 18.6 | 190.4 | 212.2 | 53.9 | 14.76 | 17.195 | 4.2 % |
| qwen7b-fp16-tp2 | chat | 4 | 104.5 | 599.3 | 617.4 | 36.1 | 9.84 | 3.057 | 0.2 % |
| qwen7b-fp16-tp2 | chat | 16 | 307.0 | 1120.9 | 2029.2 | 47.9 | 13.76 | 1.040 | 0.1 % |
| qwen7b-fp16-tp2 | chat | 64 | 587.5 | 2621.1 | 8144.1 | 98.5 | 32.94 | 0.544 | 0.1 % |
| qwen7b-fp16-tp2 | rag | 1 | 15.8 | 1525.7 | 1586.9 | 40.1 | 4.12 | 20.217 | 0.3 % |
| qwen7b-fp16-tp2 | rag | 4 | 29.8 | 3043.9 | 5617.8 | 87.9 | 10.14 | 10.712 | 0.2 % |
| qwen7b-fp16-tp2 | rag | 16 | 37.1 | 4559.0 | 23217.4 | 364.0 | 46.18 | 8.618 | 0.2 % |
| qwen7b-fp16-tp2 | rag | 64 | 39.1 | 6386.6 | 96360.3 | 1554.6 | 194.19 | 8.176 | 0.0 % |
| qwen7b-fp16-tp2 | shared_prefix | 1 | 16.3 | 1160.5 | 1177.2 | 43.6 | 4.01 | 19.561 | 0.5 % |
| qwen7b-fp16-tp2 | shared_prefix | 4 | 36.4 | 2312.3 | 4092.6 | 75.5 | 7.93 | 8.783 | 0.1 % |
| qwen7b-fp16-tp2 | shared_prefix | 16 | 49.9 | 4019.1 | 16814.5 | 254.9 | 32.29 | 6.396 | 0.1 % |
| qwen7b-fp16-tp2 | shared_prefix | 64 | 55.3 | 5529.9 | 66357.4 | 1083.3 | 134.09 | 5.776 | 0.0 % |
| qwen7b-gptq | batch | 1 | 34.1 | 496.2 | 499.7 | 25.6 | 3.76 | 4.680 | 0.1 % |
| qwen7b-gptq | batch | 4 | 91.6 | 1927.7 | 1939.6 | 28.8 | 5.61 | 1.743 | 0.1 % |
| qwen7b-gptq | batch | 16 | 154.2 | 4339.8 | 7709.0 | 68.8 | 15.21 | 1.036 | 0.1 % |
| qwen7b-gptq | batch | 64 | 182.4 | 5532.0 | 31478.9 | 305.4 | 70.24 | 0.875 | 0.0 % |
| qwen7b-gptq | chat | 1 | 38.3 | 249.8 | 254.3 | 25.2 | 6.70 | 4.171 | 0.1 % |
| qwen7b-gptq | chat | 4 | 128.6 | 926.0 | 939.8 | 27.6 | 7.99 | 1.242 | 0.1 % |
| qwen7b-gptq | chat | 16 | 293.3 | 2762.4 | 3607.7 | 43.9 | 14.11 | 0.545 | 0.2 % |
| qwen7b-gptq | chat | 64 | 421.6 | 4935.7 | 14786.6 | 132.9 | 48.69 | 0.379 | 0.1 % |
| qwen7b-gptq | rag | 1 | 13.9 | 2854.7 | 2868.1 | 27.8 | 4.64 | 11.498 | 0.0 % |
| qwen7b-gptq | rag | 4 | 18.7 | 7124.9 | 10531.2 | 103.6 | 15.64 | 8.523 | 0.1 % |
| qwen7b-gptq | rag | 16 | 20.4 | 8701.5 | 44098.4 | 658.0 | 85.53 | 7.832 | 0.0 % |
| qwen7b-gptq | rag | 64 | 20.4 | 38978.7 | 189545.2 | 2556.2 | 350.76 | 7.840 | 0.0 % |

</details>
<!-- results:end -->

## Limitations

- One GPU type (T4) and one model family (Qwen2.5): the ranking may differ elsewhere.
- Speed at low concurrency changes from one Kaggle machine to another (3B on `chat`, one request: 23.0 then 16.9
  tokens/s), because of the power cap. Variants are only compared within one session.
- The two-GPU server is priced as two one-GPU machines, which favors it: AWS sells no g4dn machine with two T4, and
  its four-T4 machine costs almost twice as much per GPU.
- The 1.5B and 3B were measured in another session than the 7B variants.
- Quality is measured on subsets, with a fixed seed: 250 GSM8K questions (5-shot) and 1,140 MMLU questions
  (zero-shot, 20 per subject). The ± values are 95 % intervals. The scores are not meant to be compared with
  published ones, which use other settings.
