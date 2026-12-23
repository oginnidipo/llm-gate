"""Chaos and failure tests: a live gateway in front of three live mock upstreams."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
import uvicorn

from llm_gate.app import create_app
from llm_gate.config import ConfigError, parse_config
from mock_upstream import MockUpstream, serve_upstream


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Gateway:
    client: httpx.AsyncClient
    a: MockUpstream
    b: MockUpstream
    c: MockUpstream
    clock: Clock

    async def chat(self, model: str = "chain", **extra: Any) -> httpx.Response:
        body = {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}
        return await self.client.post("/v1/chat/completions", json=body)

    def calls(self) -> tuple[int, int, int]:
        return len(self.a.requests), len(self.b.requests), len(self.c.requests)


@pytest.fixture
def mocks() -> Iterator[list[MockUpstream]]:
    with serve_upstream() as a, serve_upstream() as b, serve_upstream() as c:
        yield [a, b, c]


def config_for(urls: list[str], closed_port: int) -> Any:
    breaker = {"failure_threshold": 2, "cooldown_seconds": 30}
    providers = {
        name: {"base_url": url, "timeout_seconds": 0.5, "circuit_breaker": breaker}
        for name, url in zip("abc", urls, strict=True)
    }
    providers["down"] = {"base_url": f"http://127.0.0.1:{closed_port}/v1"}
    return parse_config(
        {
            "providers": providers,
            "routes": [
                {
                    "model": "chain",
                    "provider": "a",
                    "fallbacks": [
                        {"provider": "b", "upstream_model": "model-b"},
                        {"provider": "c", "upstream_model": "model-c"},
                    ],
                },
                {"model": "solo", "provider": "a"},
                {"model": "refused", "provider": "down", "fallbacks": [{"provider": "b"}]},
            ],
            "pricing": {
                "chain": {"input_per_1m_usd": 1000, "output_per_1m_usd": 1000},
                "model-b": {"input_per_1m_usd": 0, "output_per_1m_usd": 0},
            },
            "default_tenant_policy": {"budget": {"max_usd": 1000}},
        }
    )


@asynccontextmanager
async def running(app: Any) -> AsyncIterator[httpx.AsyncClient]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    deadline = time.monotonic() + 5
    while not server.started:
        if time.monotonic() > deadline or task.done():
            raise RuntimeError("gateway failed to start")
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            yield client
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=5)


@pytest.fixture
async def gw(mocks: list[MockUpstream], closed_port: int) -> AsyncIterator[Gateway]:
    clock = Clock()
    config = config_for([m.url for m in mocks], closed_port)
    async with running(create_app(config, environ={}, clock=clock)) as client:
        yield Gateway(client, *mocks, clock=clock)


@pytest.mark.parametrize("mode", ["500", "429", "401", "non-json", "disconnect"])
async def test_falls_back_when_the_primary_fails(gw: Gateway, mode: str) -> None:
    gw.a.mode = mode
    r = await gw.chat()
    assert r.status_code == 200
    assert r.json()["model"] == "model-b"
    assert gw.calls() == (1, 1, 0)


async def test_falls_back_on_timeout(gw: Gateway) -> None:
    gw.a.delay_seconds = 1.0
    assert (await gw.chat()).json()["model"] == "model-b"


async def test_falls_back_on_refused_connection(gw: Gateway) -> None:
    assert (await gw.chat("refused")).status_code == 200
    assert gw.calls() == (0, 1, 0)


async def test_tries_targets_in_order_and_returns_the_last_error(gw: Gateway) -> None:
    gw.a.mode = gw.b.mode = "500"
    assert (await gw.chat()).json()["model"] == "model-c"
    gw.c.mode = "429"
    r = await gw.chat()
    assert r.status_code == 429
    assert r.headers["retry-after"] == "3"
    assert gw.calls() == (2, 2, 2)


async def test_rejected_request_is_not_retried_or_counted(gw: Gateway) -> None:
    gw.a.mode = "400"
    for _ in range(4):
        assert (await gw.chat()).status_code == 400
    assert gw.calls() == (4, 0, 0)


async def test_breaker_opens_probes_and_recovers(gw: Gateway) -> None:
    gw.a.mode = "500"
    for _ in range(4):
        assert (await gw.chat()).status_code == 200
    assert gw.calls() == (2, 4, 0)  # open after two failures: a is skipped

    gw.clock.now += 30  # half-open: one probe, which fails and reopens
    await gw.chat()
    await gw.chat()
    assert gw.calls() == (3, 6, 0)

    gw.clock.now += 30  # half-open again: the probe succeeds and closes
    gw.a.mode = "ok"
    assert (await gw.chat()).json()["model"] == "chain"
    await gw.chat()
    assert gw.calls() == (5, 6, 0)


async def test_open_circuit_without_fallback_fails_fast(gw: Gateway) -> None:
    gw.a.mode = "500"
    assert (await gw.chat("solo")).status_code == 502
    assert (await gw.chat("solo")).status_code == 502
    r = await gw.chat("solo")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "circuit_open"
    assert r.headers["retry-after"] == "30"
    assert gw.calls() == (2, 0, 0)


async def test_stream_falls_back_before_the_first_byte(gw: Gateway) -> None:
    gw.a.mode = "500"
    r = await gw.chat(stream=True)
    assert r.status_code == 200
    assert "model-b" in r.text and "[DONE]" in r.text
    assert gw.calls() == (1, 1, 0)


async def test_broken_stream_counts_against_the_breaker_without_fallback(gw: Gateway) -> None:
    gw.a.mode = "stream-break"
    for _ in range(2):
        r = await gw.chat(stream=True)
        last = [line for line in r.text.splitlines() if line.startswith("data:")][-1]
        assert "error" in json.loads(last[5:])
    assert gw.calls() == (2, 0, 0)
    gw.a.mode = "ok"
    await gw.chat(stream=True)
    assert gw.calls() == (2, 1, 0)


async def test_successful_stream_closes_a_half_open_circuit(gw: Gateway) -> None:
    gw.a.script = ["500", "500"]
    await gw.chat()
    await gw.chat()
    gw.clock.now += 30
    await gw.chat(stream=True)
    await gw.chat()
    assert gw.calls() == (4, 2, 0)


async def test_fallback_is_priced_as_the_model_that_served_it(
    gw: Gateway, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="llm_gate")
    gw.a.script = ["500"]
    await gw.chat()
    await gw.chat()
    records = [json.loads(r.getMessage()) for r in caplog.records if r.name == "llm_gate"]
    costs = [r["cost_usd"] for r in records if "cost_usd" in r]
    assert costs == [0.0, 0.01]


async def test_seeded_chaos_never_surfaces_an_error(gw: Gateway) -> None:
    """With a healthy last target, random upstream failures stay invisible to clients."""
    rng = random.Random(1234)
    modes = ["ok", "500", "429", "disconnect", "non-json"]
    gw.a.script = [rng.choice(modes) for _ in range(60)]
    gw.b.script = [rng.choice(modes) for _ in range(60)]
    for i in range(60):
        r = await gw.chat(stream=False)
        assert r.status_code == 200, (i, r.text)
        gw.clock.now += rng.choice([0, 0, 31])
    a, b, c = gw.calls()
    assert 0 < a < 60 and b > 0 and c > 0  # breakers skipped calls; every tier was used


@pytest.mark.parametrize(
    "fallbacks,message",
    [
        ([{"provider": "nope"}], "unknown provider"),
        ([{"provider": "a"}], "same target twice"),
    ],
)
def test_bad_fallback_config_is_rejected(fallbacks: list[Any], message: str) -> None:
    data = {
        "providers": {"a": {"base_url": "http://127.0.0.1:1/v1"}},
        "routes": [{"model": "m", "provider": "a", "fallbacks": fallbacks}],
    }
    with pytest.raises(ConfigError, match=message):
        parse_config(data)
