"""End-to-end gateway integration tests for rate limits, token/USD budgets, and accounting."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from llm_gate.app import create_app
from llm_gate.config import parse_config


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds



class _AsyncBytesStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        pass


class MockUpstreamTransport(httpx.AsyncBaseTransport):
    """Deterministic mock upstream for fast, sleep-free gateway integration tests."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.usage: dict[str, int] | None = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        }
        self.stream_include_usage: bool = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)
        model = body.get("model", "fast")

        if body.get("stream"):
            chunks = [
                json.dumps(
                    {
                        "id": "chatcmpl-stream",
                        "object": "chat.completion.chunk",
                        "created": 1_700_000_000,
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": {"content": "hello "}, "finish_reason": None}
                        ],
                    }
                ),
                json.dumps(
                    {
                        "id": "chatcmpl-stream",
                        "object": "chat.completion.chunk",
                        "created": 1_700_000_000,
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}
                        ],
                    }
                ),
            ]
            if self.stream_include_usage and self.usage is not None:
                chunks.append(
                    json.dumps(
                        {
                            "id": "chatcmpl-stream",
                            "object": "chat.completion.chunk",
                            "created": 1_700_000_000,
                            "model": model,
                            "choices": [],
                            "usage": self.usage,
                        }
                    )
                )
            raw_chunks = [f"data: {c}\n\n".encode() for c in chunks] + [b"data: [DONE]\n\n"]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_AsyncBytesStream(raw_chunks),
            )

        payload: dict[str, Any] = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello world from upstream"},
                    "finish_reason": "stop",
                }
            ],
        }
        if self.usage is not None:
            payload["usage"] = self.usage
        return httpx.Response(200, json=payload)


@asynccontextmanager
async def make_client(
    config_data: dict[str, Any],
    *,
    clock: FakeClock,
    upstream: MockUpstreamTransport | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, MockUpstreamTransport, Any]]:
    mock = upstream or MockUpstreamTransport()
    cfg = parse_config(
        {
            "providers": {"primary": {"base_url": "http://mock-upstream/v1"}},
            "routes": [{"model": "fast", "provider": "primary"}],
            **config_data,
        }
    )
    app = create_app(cfg, transport=mock, environ={}, clock=clock)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            yield client, mock, app


CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hello gateway"}]}


async def test_gateway_sliding_window_rate_limit() -> None:
    clock = FakeClock(100.0)
    cfg = {
        "tenants": {
            "team-a": {"rate_limit": {"requests": 2, "window_seconds": 10.0}},
        }
    }
    async with make_client(cfg, clock=clock) as (client, mock, _):
        r1 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r1.status_code == 200
        assert r1.headers["x-ratelimit-limit-requests"] == "2"
        assert r1.headers["x-ratelimit-remaining-requests"] == "1"

        clock.advance(3.0)
        r2 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r2.status_code == 200
        assert r2.headers["x-ratelimit-remaining-requests"] == "0"

        # 3rd request rejected with 429 + Retry-After; upstream not called
        r3 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r3.status_code == 429
        assert r3.headers["retry-after"] == "7"
        assert r3.json()["error"]["type"] == "rate_limit_error"
        assert r3.json()["error"]["code"] == "rate_limit_exceeded"
        assert len(mock.calls) == 2

        # Slide window past first request (t=110.1) -> allowed again
        clock.advance(7.1)
        r4 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r4.status_code == 200
        assert len(mock.calls) == 3


async def test_gateway_token_budget_and_tenant_isolation() -> None:
    clock = FakeClock(500.0)
    cfg = {
        "tenants": {
            "team-a": {"budget": {"max_tokens": 250, "window_seconds": 60.0}},
            "team-b": {"budget": {"max_tokens": 250, "window_seconds": 60.0}},
        }
    }
    async with make_client(cfg, clock=clock) as (client, mock, _):
        # Each call uses 150 tokens: 2 calls = 300 >= 250
        r1 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        r2 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r1.status_code == 200
        assert r2.status_code == 200

        # 3rd call for team-a is blocked by token budget
        r3 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r3.status_code == 429
        assert r3.json()["error"]["type"] == "insufficient_quota"
        assert r3.json()["error"]["code"] == "budget_exceeded"
        assert "tokens" in r3.json()["error"]["message"]
        assert int(r3.headers["retry-after"]) == 60
        assert len(mock.calls) == 2

        # team-b is isolated and still succeeds
        rb = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-b"})
        assert rb.status_code == 200
        assert len(mock.calls) == 3


async def test_gateway_usd_budget_enforcement() -> None:
    clock = FakeClock(1000.0)
    # 100 prompt tokens @ $100/1M = $0.01; 50 completion tokens @ $200/1M = $0.01 => $0.02/req
    cfg = {
        "pricing": {
            "fast": {"input_per_1m_usd": 100.0, "output_per_1m_usd": 200.0},
        },
        "tenants": {
            "team-a": {"budget": {"max_usd": 0.03, "window_seconds": 120.0}},
        },
    }
    async with make_client(cfg, clock=clock) as (client, mock, app):
        r1 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r1.status_code == 200
        assert app.state.enforcer.snapshot("team-a").budget_usd == pytest.approx(0.02)

        r2 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r2.status_code == 200
        assert app.state.enforcer.snapshot("team-a").budget_usd == pytest.approx(0.04)

        # 3rd call blocked by USD budget ($0.04 >= $0.03)
        r3 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "budget_exceeded"
        assert "usd" in r3.json()["error"]["message"].lower()
        assert len(mock.calls) == 2

        # After window slides past 120s, team-a is allowed again
        clock.advance(121.0)
        r4 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r4.status_code == 200


async def test_gateway_fallback_estimation_when_usage_missing() -> None:
    clock = FakeClock(0.0)
    mock = MockUpstreamTransport()
    mock.usage = None
    cfg = {
        "tenants": {
            "team-a": {"budget": {"max_tokens": 5, "window_seconds": 60.0}},
        }
    }
    async with make_client(cfg, clock=clock, upstream=mock) as (client, _, app):
        r1 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r1.status_code == 200
        assert app.state.enforcer.snapshot("team-a").budget_tokens >= 5

        r2 = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "team-a"})
        assert r2.status_code == 429
        assert r2.json()["error"]["code"] == "budget_exceeded"


async def test_gateway_streaming_usage_and_budget_accounting() -> None:
    clock = FakeClock(0.0)
    mock = MockUpstreamTransport()
    mock.stream_include_usage = True
    cfg = {
        "pricing": {"fast": {"input_per_1m_usd": 100.0, "output_per_1m_usd": 200.0}},
        "tenants": {
            "stream-exact": {"budget": {"max_tokens": 100, "window_seconds": 60.0}},
            "stream-est": {"budget": {"max_tokens": 5, "window_seconds": 60.0}},
        },
    }
    async with make_client(cfg, clock=clock, upstream=mock) as (client, _, app):
        # 1. Upstream sends usage in final SSE chunk -> exact 150 tokens & $0.02 recorded
        r1 = await client.post(
            "/v1/chat/completions",
            json={**CHAT, "stream": True},
            headers={"x-tenant-id": "stream-exact"},
        )
        assert r1.status_code == 200
        assert "data: [DONE]" in r1.text
        snap = app.state.enforcer.snapshot("stream-exact")
        assert snap.budget_tokens == 150
        assert snap.budget_usd == pytest.approx(0.02)

        r2 = await client.post(
            "/v1/chat/completions",
            json={**CHAT, "stream": True},
            headers={"x-tenant-id": "stream-exact"},
        )
        assert r2.status_code == 429
        assert r2.json()["error"]["code"] == "budget_exceeded"

        # 2. Upstream omits usage in SSE -> fallback estimation from prompt + delta text
        mock.stream_include_usage = False
        r3 = await client.post(
            "/v1/chat/completions",
            json={**CHAT, "stream": True},
            headers={"x-tenant-id": "stream-est"},
        )
        assert r3.status_code == 200
        assert app.state.enforcer.snapshot("stream-est").budget_tokens >= 5

        r4 = await client.post(
            "/v1/chat/completions",
            json={**CHAT, "stream": True},
            headers={"x-tenant-id": "stream-est"},
        )
        assert r4.status_code == 429
        assert r4.json()["error"]["code"] == "budget_exceeded"


async def test_gateway_default_tenant_policy_and_exemption() -> None:
    clock = FakeClock(0.0)
    cfg = {
        "default_tenant_policy": {
            "rate_limit": {"requests": 1, "window_seconds": 60.0},
        },
        "tenants": {
            "vip": {},
        },
    }
    async with make_client(cfg, clock=clock) as (client, _, _):
        # Anonymous (no X-Tenant-Id) uses "default" bucket under default_tenant_policy
        assert (await client.post("/v1/chat/completions", json=CHAT)).status_code == 200
        assert (await client.post("/v1/chat/completions", json=CHAT)).status_code == 429

        # Explicit empty policy exempts "vip" from default_tenant_policy
        for _ in range(3):
            r = await client.post("/v1/chat/completions", json=CHAT, headers={"x-tenant-id": "vip"})
            assert r.status_code == 200
