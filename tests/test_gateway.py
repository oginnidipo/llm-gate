"""Integration tests against a live gateway and a live mock upstream over real sockets."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import uvicorn

from llm_gate.app import create_app
from llm_gate.config import parse_config
from mock_upstream import MockUpstream

ENV = {"PRIMARY_KEY": "sk-primary", "BACKUP_KEY": "sk-backup"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_config(upstream: MockUpstream, closed_port: int, **primary: Any) -> Any:
    return parse_config(
        {
            "providers": {
                "primary": {
                    "base_url": upstream.url,
                    "api_key_env": "PRIMARY_KEY",
                    "timeout_seconds": 2,
                    **primary,
                },
                "backup": {"base_url": upstream.url, "api_key_env": "BACKUP_KEY"},
                "down": {"base_url": f"http://127.0.0.1:{closed_port}/v1"},
            },
            "routes": [
                {"model": "fast", "provider": "primary"},
                {"model": "alias", "provider": "backup", "upstream_model": "vendor/real-model"},
                {"model": "dead", "provider": "down"},
            ],
        }
    )


@asynccontextmanager
async def live_gateway(config: Any) -> AsyncIterator[str]:
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(config, environ=ENV), host="127.0.0.1", port=port, log_level="warning"
        )
    )
    task = asyncio.create_task(server.serve())
    deadline = time.monotonic() + 5
    while not server.started:
        if time.monotonic() > deadline or task.done():
            raise RuntimeError("gateway failed to start")
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=5)


@pytest.fixture
async def gateway(
    upstream: MockUpstream, closed_port: int
) -> AsyncIterator[tuple[str, MockUpstream]]:
    async with live_gateway(make_config(upstream, closed_port)) as base:
        yield base, upstream


Client = tuple[str, MockUpstream]

CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


async def test_healthz(gateway: Client) -> None:
    base, _ = gateway
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{base}/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "0.1.0"}


async def test_models_lists_routes(gateway: Client) -> None:
    base, _ = gateway
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{base}/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert [(m["id"], m["owned_by"]) for m in body["data"]] == [
        ("fast", "primary"),
        ("alias", "backup"),
        ("dead", "down"),
    ]
    assert "x-request-id" in r.headers


async def test_chat_completion_is_proxied(gateway: Client) -> None:
    base, up = gateway
    async with httpx.AsyncClient() as c:
        r = await c.post(
            f"{base}/v1/chat/completions",
            json={**CHAT, "temperature": 0.2},
            headers={"x-tenant-id": "team-a", "x-request-id": "req-123"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "hello from fast"
    assert body["usage"]["total_tokens"] == 10
    assert r.headers["x-request-id"] == "req-123"

    sent = up.last
    assert sent.path == "/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer sk-primary"
    assert sent.headers["x-request-id"] == "req-123"
    assert sent.body["temperature"] == 0.2
    assert "x-tenant-id" not in sent.headers


async def test_alias_rewrites_model_and_uses_route_provider_key(gateway: Client) -> None:
    base, up = gateway
    async with httpx.AsyncClient() as c:
        r = await c.post(
            f"{base}/v1/chat/completions",
            json={"model": "alias", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 200
    assert up.last.body["model"] == "vendor/real-model"
    assert up.last.headers["authorization"] == "Bearer sk-backup"
    assert r.json()["model"] == "vendor/real-model"


async def test_generated_request_id(gateway: Client) -> None:
    base, up = gateway
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT)
    rid = r.headers["x-request-id"]
    assert len(rid) == 32
    assert up.last.headers["x-request-id"] == rid


async def test_streaming_passthrough(gateway: Client) -> None:
    base, up = gateway
    events: list[str] = []
    arrivals: list[float] = []
    async with (
        httpx.AsyncClient(timeout=10) as c,
        c.stream("POST", f"{base}/v1/chat/completions", json={**CHAT, "stream": True}) as r,
    ):
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        async for line in r.aiter_lines():
            if line.startswith("data: "):
                events.append(line[len("data: ") :])
                arrivals.append(time.monotonic())
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
    assert text == "hello"
    assert up.last.body["stream"] is True
    # The mock spaces chunks 50 ms apart; a buffered relay would deliver them together.
    assert arrivals[-1] - arrivals[0] >= 0.1


async def test_stream_upstream_5xx_returns_json_error(gateway: Client) -> None:
    base, up = gateway
    up.mode = "500"
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json={**CHAT, "stream": True})
    assert r.status_code == 502
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["error"]["code"] == "upstream_error"


async def test_stream_breaks_midway_emits_error_event(gateway: Client) -> None:
    base, up = gateway
    up.mode = "stream-break"
    async with (
        httpx.AsyncClient(timeout=10) as c,
        c.stream("POST", f"{base}/v1/chat/completions", json={**CHAT, "stream": True}) as r,
    ):
        assert r.status_code == 200
        text = (await r.aread()).decode()
    events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    assert "[DONE]" not in events
    last = json.loads(events[-1])
    assert last["error"]["type"] == "upstream_error"


async def test_upstream_500_becomes_502(gateway: Client) -> None:
    base, up = gateway
    up.mode = "500"
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT)
    assert r.status_code == 502
    err = r.json()["error"]
    assert err["type"] == "upstream_error"
    assert err["code"] == "upstream_error"
    assert "internal failure" in err["message"]


async def test_upstream_401_becomes_502(gateway: Client) -> None:
    base, up = gateway
    up.mode = "401"
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT)
    assert r.status_code == 502
    assert "bad key" not in json.dumps({"k": r.json()["error"]["code"]})


async def test_upstream_429_is_relayed_with_retry_after(gateway: Client) -> None:
    base, up = gateway
    up.mode = "429"
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT)
    assert r.status_code == 429
    assert r.headers["retry-after"] == "3"
    assert r.json()["error"]["code"] == "upstream_rejected_request"


async def test_upstream_non_json_becomes_502(gateway: Client) -> None:
    base, up = gateway
    up.mode = "non-json"
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT)
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "upstream_protocol_error"


async def test_upstream_disconnect_becomes_502(gateway: Client) -> None:
    base, up = gateway
    up.mode = "disconnect"
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT)
    assert r.status_code == 502
    assert r.json()["error"]["code"] in {"upstream_protocol_error", "upstream_unavailable"}


async def test_upstream_timeout_becomes_504(upstream: MockUpstream, closed_port: int) -> None:
    upstream.delay_seconds = 1.5
    async with (
        live_gateway(make_config(upstream, closed_port, timeout_seconds=0.3)) as base,
        httpx.AsyncClient(timeout=10) as c,
    ):
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT)
        s = await c.post(f"{base}/v1/chat/completions", json={**CHAT, "stream": True})
    for resp in (r, s):
        assert resp.status_code == 504
        assert resp.json()["error"]["code"] == "upstream_timeout"


async def test_connection_refused_becomes_502(gateway: Client) -> None:
    base, _ = gateway
    async with httpx.AsyncClient() as c:
        r = await c.post(
            f"{base}/v1/chat/completions",
            json={"model": "dead", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "upstream_unavailable"


async def test_unknown_model_404(gateway: Client) -> None:
    base, up = gateway
    async with httpx.AsyncClient() as c:
        r = await c.post(
            f"{base}/v1/chat/completions",
            json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"
    assert r.json()["error"]["param"] == "model"
    assert up.requests == []


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"{not json", "invalid_json"),
        (b"[]", "invalid_request"),
        (json.dumps({"messages": []}).encode(), "invalid_request"),
        (json.dumps({"model": "fast", "messages": []}).encode(), "invalid_request"),
        (json.dumps({"model": "fast", "messages": "hi"}).encode(), "invalid_request"),
        (json.dumps({**CHAT, "stream": "yes please"}).encode(), "invalid_request"),
    ],
)
async def test_bad_requests_return_400(gateway: Client, content: bytes, code: str) -> None:
    base, up = gateway
    async with httpx.AsyncClient() as c:
        r = await c.post(
            f"{base}/v1/chat/completions",
            content=content,
            headers={"content-type": "application/json"},
        )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == code
    assert up.requests == []


@pytest.mark.parametrize(
    "headers",
    [{"x-tenant-id": "bad tenant!"}, {"x-tenant-id": ""}, {"x-request-id": "a b"}],
)
async def test_malformed_context_headers_return_400(
    gateway: Client, headers: dict[str, str]
) -> None:
    base, up = gateway
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{base}/v1/chat/completions", json=CHAT, headers=headers)
        m = await c.get(f"{base}/v1/models", headers=headers)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_header"
    assert m.status_code == 400
    assert up.requests == []


async def test_unknown_path_returns_openai_error(gateway: Client) -> None:
    base, _ = gateway
    async with httpx.AsyncClient() as c:
        r = await c.get(f"{base}/v1/nope")
    assert r.status_code == 404
    assert "error" in r.json()
