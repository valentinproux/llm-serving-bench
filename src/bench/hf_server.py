"""Naive reference: Hugging Face transformers `generate`, one request at a time, behind the same OpenAI-compatible
API as vLLM, so that the same client measures both.

"Naive" on purpose, as most first deployments are: no batching of concurrent requests (they wait in a queue, and
the wait counts in their time to first token), a contiguous KV cache per request, eager PyTorch. Same chat
template, greedy decoding and fixed output length as the vLLM runs.

    python -m bench.hf_server --model Qwen/Qwen2.5-1.5B-Instruct --served-model-name hf-1.5b --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from bench.fake_server import OpenAICompatServer


class Backend(Protocol):
    def prompt_ids(self, messages: list[dict]) -> list[int]: ...
    def decode(self, token_id: int) -> str: ...
    def generate(self, prompt_ids: list[int], n: int, on_token: Callable[[int], None]) -> None:
        """Blocking: generate exactly n tokens, calling on_token for each as soon as it is produced."""


class TransformersBackend:
    def __init__(self, model: str, dtype: str = "float16", seed: int = 0) -> None:
        import torch  # noqa: PLC0415  (GPU machine only)
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        torch.manual_seed(seed)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype)).to("cuda").eval()

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        # Template as text, then tokenize: the same token ids as vLLM's chat endpoint.
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False).input_ids

    def decode(self, token_id: int) -> str:
        return self.tok.decode([token_id])

    def generate(self, prompt_ids: list[int], n: int, on_token: Callable[[int], None]) -> None:
        from transformers.generation.streamers import BaseStreamer  # noqa: PLC0415

        class Streamer(BaseStreamer):
            def __init__(self) -> None:
                self.prompt_seen = False

            def put(self, value) -> None:
                if not self.prompt_seen:  # generate() first passes the prompt itself
                    self.prompt_seen = True
                    return
                for t in value.reshape(-1).tolist():
                    on_token(int(t))

            def end(self) -> None:
                pass

        ids = self.torch.tensor([prompt_ids], device="cuda")
        with self.torch.inference_mode():
            self.model.generate(
                input_ids=ids,
                attention_mask=self.torch.ones_like(ids),
                max_new_tokens=n,
                min_new_tokens=n,  # fixed output length, like ignore_eos in vLLM
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
                streamer=Streamer(),
            )


class HFServer(OpenAICompatServer):
    def __init__(self, backend: Backend, model: str) -> None:
        super().__init__(model)
        self.backend = backend
        self.lock = asyncio.Lock()  # one generation at a time
        self.pool = ThreadPoolExecutor(max_workers=1)

    def count_prompt(self, req: dict) -> int:
        return len(self.backend.prompt_ids(req["messages"]))

    async def generate(self, req: dict) -> AsyncIterator[str]:
        n = int(req.get("max_tokens", 16))
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[int | None] = asyncio.Queue()
        async with self.lock:
            ids = self.backend.prompt_ids(req["messages"])

            def run() -> None:
                try:
                    self.backend.generate(ids, n, lambda t: loop.call_soon_threadsafe(queue.put_nowait, t))
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            fut = loop.run_in_executor(self.pool, run)
            while (t := await queue.get()) is not None:
                # A token can decode to "" (part of a multi-byte character): send a space so that every token is
                # one non-empty chunk and the first one marks the time to first token.
                yield self.backend.decode(t) or " "
            await fut


async def serve(host: str, port: int, server: HFServer) -> None:
    srv = await asyncio.start_server(server.handle, host, port)
    async with srv:
        await srv.serve_forever()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    # The model is loaded before the port opens: /health answering means ready.
    backend = TransformersBackend(a.model, a.dtype, a.seed)
    asyncio.run(serve(a.host, a.port, HFServer(backend, a.served_model_name)))


if __name__ == "__main__":
    main()
