"""The transformers reference server, with a stub model in place of transformers (not installed on the laptop)."""

import asyncio
import threading
import time

import pytest

from bench import client
from bench.config import ServerConfig
from bench.hf_server import HFServer
from bench.server import transformers_command
from tests.conftest import free_port


class StubBackend:
    """Blocking generation, 5 ms per token, like a model that can only do one request at a time."""

    def prompt_ids(self, messages):
        return list(range(10 + len(messages)))

    def decode(self, token_id):
        return "" if token_id == 1 else f" x{token_id}"  # token 1 decodes to "" (partial character)

    def generate(self, prompt_ids, n, on_token):
        for i in range(n):
            time.sleep(0.005)
            on_token(i)


@pytest.fixture
def hf_url():
    loop = asyncio.new_event_loop()
    port = free_port()
    server = loop.run_until_complete(asyncio.start_server(HFServer(StubBackend(), "hf").handle, "127.0.0.1", port))
    threading.Thread(target=loop.run_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    loop.call_soon_threadsafe(server.close)
    loop.call_soon_threadsafe(loop.stop)


def prompt(n):
    return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": n}


def test_streams_exact_length_and_usage(hf_url):
    results, _ = asyncio.run(client.run_load(hf_url, "hf", [prompt(20)], 1))
    r = results[0]
    assert r.ok and r.output_tokens == 20 and r.prompt_tokens == 11
    assert 0.004 < r.tpot_s < 0.02


def test_requests_are_served_one_at_a_time(hf_url):
    # 4 concurrent requests of 20 tokens at 5 ms: serial service takes about 4 x 0.1 s, and the last request waits
    # for the three others before its first token.
    results, duration = asyncio.run(client.run_load(hf_url, "hf", [prompt(20)] * 4, 4))
    assert duration > 0.38
    assert max(r.ttft_s for r in results) > 0.28


def test_transformers_command_rejects_options():
    cmd = transformers_command(ServerConfig(id="h", model="Qwen/Qwen2.5-1.5B-Instruct", engine="transformers"), 8000)
    assert cmd[1:3] == ["-m", "bench.hf_server"] and cmd[cmd.index("--dtype") + 1] == "float16"
    with pytest.raises(ValueError):
        transformers_command(ServerConfig(id="h", model="m", engine="transformers", tensor_parallel_size=2), 8000)
