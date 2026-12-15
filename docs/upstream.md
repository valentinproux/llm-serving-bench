# vLLM issues met during the benchmark

Bugs or missing documentation found while running vLLM on T4 GPUs, each with a minimal example.

## Speculative decoding refuses a same-tokenizer draft whose embedding matrix is padded differently

vLLM 0.33.0. `Qwen/Qwen2.5-0.5B-Instruct` (vocab_size 151936) cannot draft for `Qwen/Qwen2.5-7B-Instruct` or its
AWQ version (vocab_size 152064), although both use the same tokenizer (151,665 tokens); the difference is padding
of the embedding matrix.

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq --max-model-len 2048 \
  --speculative-config '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}'
# pydantic ValidationError for SpeculativeConfig: Target and draft model should have the same vocabulary size.
# Target model vocab_size=152064. Draft model vocab_size=151936.
```

Possible contribution: compare the tokenizers rather than `vocab_size`, and mask logits beyond the smaller
vocabulary; or at least document the constraint and this common Qwen2.5 pairing. To check first: whether an issue
already exists upstream.

## `--no-enable-prefix-caching` is accepted but not in the help

vLLM 0.33.0 lists `--enable-prefix-caching, --disable-prefix-caching`; `--no-enable-prefix-caching` also works
(server log: `enable_prefix_caching=False`). Minor; worth a line in the docs at most.
