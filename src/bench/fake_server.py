"""A fake OpenAI-compatible server with known timings, for tests and dry runs on a machine without a GPU.

It answers /health, /v1/models and streaming /v1/chat/completions: after `ttft` seconds it streams `max_tokens`
tokens, one per chunk, `token` seconds apart, then a usage chunk. Since the timings are known, tests can check that
the client measures them correctly. Plain asyncio sockets (no web framework) keep the dependency list short, and
real sockets make the streaming timings real.

    python -m bench.fake_server --port 8000 --ttft 0.05 --token 0.005
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import AsyncIterator


class OpenAICompatServer:
    """Minimal HTTP/1.1 server for the part of the OpenAI API the benchmark uses. Subclasses provide the tokens."""

    def __init__(self, model: str, fail_every: int = 0):
        self.model = model
        self.fail_every = fail_every  # every n-th completion request answers HTTP 500 (0: never)
        self.completions = 0

    def count_prompt(self, req: dict) -> int:
        raise NotImplementedError

    def generate(self, req: dict) -> AsyncIterator[str]:
        """Yield the text of each generated token."""
        raise NotImplementedError

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:  # keep-alive: several requests per connection
                head = await reader.readuntil(b"\r\n\r\n")
                lines = head.decode().split("\r\n")
                method, path, _ = lines[0].split(" ", 2)
                headers = {k.lower(): v.strip() for k, v in (h.split(":", 1) for h in lines[1:] if ":" in h)}
                body = await reader.readexactly(int(headers.get("content-length", 0)))
                await self.route(method, path, body, writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def route(self, method: str, path: str, body: bytes, writer: asyncio.StreamWriter) -> None:
        if method == "GET" and path == "/health":
            await self.send_json(writer, 200, {})
        elif method == "GET" and path == "/v1/models":
            await self.send_json(writer, 200, {"object": "list", "data": [{"id": self.model, "object": "model"}]})
        elif method == "POST" and path == "/v1/chat/completions":
            self.completions += 1
            if self.fail_every and self.completions % self.fail_every == 0:
                await self.send_json(writer, 500, {"error": "injected failure"})
            else:
                await self.stream_completion(json.loads(body), writer)
        else:
            await self.send_json(writer, 404, {"error": "not found"})

    async def send_json(self, writer: asyncio.StreamWriter, status: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        writer.write(
            f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode()
            + data
        )
        await writer.drain()

    async def stream_completion(self, req: dict, writer: asyncio.StreamWriter) -> None:
        prompt_tokens = self.count_prompt(req)
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")

        async def event(obj: dict | str) -> None:
            payload = obj if isinstance(obj, str) else json.dumps(obj)
            data = f"data: {payload}\n\n".encode()
            writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            await writer.drain()

        base = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": self.model}
        # Like vLLM, the first chunk carries the role and no text: it must not count as the first token.
        await event({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
        n = 0
        async for text in self.generate(req):
            n += 1
            await event({**base, "choices": [{"index": 0, "delta": {"content": text}}]})
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n}
        await event({**base, "choices": [], "usage": usage})
        await event("[DONE]")
        writer.write(b"0\r\n\r\n")
        await writer.drain()


class FakeServer(OpenAICompatServer):
    """Known timings: first token after `ttft` seconds, then one token every `token` seconds, no compute limit."""

    def __init__(self, ttft: float = 0.02, token: float = 0.002, model: str = "fake-model", fail_every: int = 0):
        super().__init__(model, fail_every)
        self.ttft = ttft
        self.token = token

    def count_prompt(self, req: dict) -> int:
        return sum(len(m["content"].split()) for m in req["messages"])

    async def generate(self, req: dict) -> AsyncIterator[str]:
        await asyncio.sleep(self.ttft)
        for i in range(int(req.get("max_tokens", 16))):
            if i:
                await asyncio.sleep(self.token)
            yield f" t{i}"


async def serve(host: str, port: int, **kwargs) -> None:
    server = await asyncio.start_server(FakeServer(**kwargs).handle, host, port)
    async with server:
        await server.serve_forever()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ttft", type=float, default=0.02)
    ap.add_argument("--token", type=float, default=0.002)
    ap.add_argument("--model", default="fake-model")
    ap.add_argument("--fail-every", type=int, default=0)
    a = ap.parse_args(argv)
    asyncio.run(serve(a.host, a.port, ttft=a.ttft, token=a.token, model=a.model, fail_every=a.fail_every))


if __name__ == "__main__":
    main()
