import asyncio
import socket
import threading

import pytest

from bench.fake_server import FakeServer


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_server():
    """Start a fake server in a background thread; yields a function (ttft, token, fail_every) -> base URL."""
    started = []

    def start(ttft=0.02, token=0.002, fail_every=0, model="fake-model"):
        port = free_port()
        loop = asyncio.new_event_loop()
        srv = FakeServer(ttft=ttft, token=token, model=model, fail_every=fail_every)
        server = loop.run_until_complete(asyncio.start_server(srv.handle, "127.0.0.1", port))
        threading.Thread(target=loop.run_forever, daemon=True).start()
        started.append((loop, server))
        return f"http://127.0.0.1:{port}"

    yield start
    for loop, server in started:
        loop.call_soon_threadsafe(server.close)
        loop.call_soon_threadsafe(loop.stop)


class WordTokenizer:
    """Stand-in for the Qwen tokenizer in tests: one token per whitespace-separated word."""

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []

    def encode(self, text):
        ids = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            ids.append(self.vocab[w])
        return ids

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)
