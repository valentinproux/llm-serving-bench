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

## vLLM on the Kaggle T4 (compute capability 7.5)

Filled from `results/pilot/compat.json` (pilot session): installed version, minimum compute capability declared
for each quantization method, flags listed by `vllm serve --help=all`, and one smoke test per option.

| Option | Status |
| --- | --- |
| fp16 (`--dtype half`) | to check |
| AWQ | to check |
| GPTQ | to check |
| Prefix caching | to check |
| Speculative decoding, 0.5B draft before the 7B | to check |
