# Compatibility: models and vLLM options on a T4

Checked before fixing the plan. A row stays "to check" until it has been tested on the Kaggle GPU.

## Models on the Hugging Face Hub (checked 2026-12-15)

| Repository | Exists | Notes from `config.json` |
| --- | --- | --- |
| `Qwen/Qwen2.5-0.5B-Instruct` | yes | `vocab_size` 151936, stored in bf16 (loaded as fp16) |
| `Qwen/Qwen2.5-1.5B-Instruct` | yes | |
| `Qwen/Qwen2.5-3B-Instruct` | yes | |
| `Qwen/Qwen2.5-7B-Instruct` | yes | `vocab_size` 152064, stored in bf16 (loaded as fp16) |
| `Qwen/Qwen2.5-7B-Instruct-AWQ` | yes | AWQ 4 bits, group size 128, GEMM version, fp16 |
| `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` | yes | GPTQ 4 bits, group size 128, `desc_act` false, fp16 |

The draft model (0.5B) and the 7B target declare different `vocab_size` values. The tokenizer is the same; the
difference is embedding padding. Whether vLLM accepts the pair for speculative decoding is tested in the pilot
(`smoke-spec-awq` in `bench.compat`).

## vLLM on the Kaggle T4 (compute capability 7.5), pilot session of 2026-12-15

Environment: vLLM 0.33.0, torch 2.14.0, CUDA 13.0, driver 580.178.04, Python 3.13.16, 2 x Tesla T4.
Source: `results/pilot/compat.json`, `results/pilot/compat_logs/`, `results/pilot/vllm_serve_help.txt`.

| Option | Min. capability declared by vLLM | Smoke test (server start + one request) | Status |
| --- | --- | --- | --- |
| fp16 (`--dtype half`), 1.5B | | pilot measurements | supported |
| Prefix caching | | started in 112 s, answer OK | supported |
| AWQ (`--quantization awq`), 7B | `awq` 75, `awq_marlin` 75 | started in 169 s, answer OK | supported |
| GPTQ (`--quantization gptq`), 7B | `gptq` 60, `gptq_marlin` 60 | started in 175 s, answer OK | supported |
| Speculative decoding, 0.5B draft before the 7B AWQ | | refused at start-up | **not supported, removed** |
| Speculative decoding, ngram before the 7B AWQ | | started in 205 s, 25 of 40 draft tokens accepted (session `fp16_b`) | supported |
| Speculative decoding, ngram before the 7B fp16 on 2 GPUs | | started in 236 s, 25 of 40 draft tokens accepted (session `fp16_b`) | supported |

Speculative decoding error (vLLM 0.33.0, `SpeculativeConfig` validation):

> Target and draft model should have the same vocabulary size. Target model vocab_size=152064. Draft model
> vocab_size=151936.

The two models share the tokenizer (checked: identical `tokenizer.json`, 151,665 tokens for the 0.5B, 3B and 7B);
only the size of the embedding matrix differs. The 1.5B and 3B declare `vocab_size` 151936, like the 0.5B, so a
0.5B draft before the 3B passes this check (not tested yet). vLLM checks `vocab_size`, so
the 0.5B cannot draft for the 7B. Following the project rule, this pair is removed from the plan, without a
workaround (such as editing the draft's `config.json`).

Decision (2026-12-15): speculative decoding is measured with the **ngram** method (prompt lookup) before the 7B.
No draft model: the proposed tokens are copied from an earlier occurrence of the last n tokens in the context,
which should suit the `rag` workload (answers that quote the documents) more than `chat`. Settings for the smoke
tests: 4 speculative tokens, n-grams of 2 to 4 tokens. The acceptance rate is read from the server's `/metrics`
counters (`server_counters` in each result line).

Flags: `vllm serve --help=all` documents `--enable-prefix-caching, --disable-prefix-caching`. The harness passes
`--no-enable-prefix-caching`, which is not listed but is accepted: the server log shows
`enable_prefix_caching=False`.

The ngram acceptance rate above comes from one prompt that asks the model to repeat a sentence: it shows that the
option works, not what it brings on a real workload.

## Attention backend on the T4 (session `fp16_b`, 2026-12-16)

On compute capability 7.5, vLLM 0.33.0 offers `TRITON_ATTN` (its default choice) and `FLEX_ATTENTION`. Qwen2.5-1.5B
fp16, `rag` workload, means of 3 repetitions (`results/diag/attn_diag.jsonl`):

| Setting | Conc. | Output tok/s | TTFT p50 (ms) | TPOT p50 (ms) | Latency p99 (s) |
| --- | --- | --- | --- | --- | --- |
| `TRITON_ATTN` | 1 | 31.6 | 925 | 17.5 | 2.05 |
| `FLEX_ATTENTION` | 1 | 21.6 | 828 | 33.7 | 2.99 |
| `TRITON_ATTN`, 8,192 tokens per step | 1 | 31.0 | 948 | 17.7 | 2.09 |
| `TRITON_ATTN` | 16 | 59.6 | 2,836 | 226.7 | 28.70 |
| `FLEX_ATTENTION` | 16 | 31.1 | 3,405 | 471.9 | 44.57 |
| `TRITON_ATTN`, 8,192 tokens per step | 16 | 57.9 | 8,897 | 138.8 | 21.07 |

The default stays. Neither setting explains why `transformers` reads the same prompt in 374 ms: the cause is open.

## Power cap: one request at a time decodes slowly

In session `fp16_b`, a single `chat` request on the 7B (2 GPUs) started at 28 tok/s, fell to about 12 within a minute
and stayed there: 82 ms per token, against 37 ms with four requests. The `clock_diag` session (2026-12-21) reproduced
it while sampling the GPUs every second (`results/diag/clock_diag.gpu.csv`, `figures/clock_diag_7b_chat.png`):

| Model, `chat` | Conc. | TPOT p50 (ms) | Core clock of the slowest GPU, mean (MHz) | Power (W) |
| --- | --- | --- | --- | --- |
| 7B, 2 GPUs | 1 | 82 | 337 | 63 |
| 7B, 2 GPUs | 4 | 37 | 795 | 66 |
| 3B, 1 GPU | 1 | 59 | 357 | 64 |
| 3B, 1 GPU | 4 | 33 | 829 | 65 |

- The GPUs are not idle (99 % utilization) and lightly loaded clocks are not the cause. The driver reports the
  software power cap (`0x4`), the only slowdown reason seen in the session.
- On the 7B, one GPU is at 500 MHz or less in 98 % of the samples, never both at once; they swap roles every 15 to
  30 s. With tensor parallelism each step waits for the slower GPU.
- Why one request ends up at a lower clock than four, at about the same power, is not explained by these data.

Consequences for the results:

- Low-concurrency figures are real for a T4 under its power cap, but they depend on the machine: the 3B gave 23.0
  tok/s in session `fp16_a` and 16.9 in `clock_diag` (`chat`, concurrency 1). At concurrency 4 the gap is 4 %.
- The spread between repetitions of one session does not show this. Variants must be compared within one session.
