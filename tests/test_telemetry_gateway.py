"""Redaction, metrics and spans through a running gateway and mock upstream."""

import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prometheus_client.parser import text_string_to_metric_families

from llm_gate.app import create_app
from llm_gate.config import parse_config
from mock_upstream import MockUpstream, serve_upstream
from test_fallback import running

SECRET = "jane@example.com"
PROMPT = f"my email is {SECRET} and my ssn is 123-45-6789"


@pytest.fixture
def mocks() -> Iterator[tuple[MockUpstream, MockUpstream]]:
    with serve_upstream() as primary, serve_upstream() as backup:
        yield primary, backup


@pytest.fixture
async def gateway(mocks: tuple[MockUpstream, MockUpstream]) -> AsyncIterator[Any]:
    primary, backup = mocks
    config = parse_config(
        {
            "providers": {"primary": {"base_url": primary.url}, "backup": {"base_url": backup.url}},
            "routes": [
                {"model": "safe", "provider": "primary", "fallbacks": [{"provider": "backup"}]},
                {"model": "raw", "provider": "primary", "redaction": {"entities": []}},
                {"model": "out-only", "provider": "primary", "redaction": {"request": False}},
            ],
            "redaction": {},
            "pricing": {"safe": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 2.0}},
            "tenants": {"team-a": {}, "broke": {"budget": {"max_tokens": 1}}},
        }
    )
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = create_app(config, environ={}, tracer_provider=provider)
    async with running(app) as client:
        yield client, exporter


async def _chat(
    client: httpx.AsyncClient, model: str, *, tenant: str = "team-a", **extra: Any
) -> httpx.Response:
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}], **extra}
    return await client.post("/v1/chat/completions", json=body, headers={"x-tenant-id": tenant})


Samples = dict[tuple[str, frozenset[tuple[str, str]]], float]


async def _samples(client: httpx.AsyncClient) -> Samples:
    text = (await client.get("/metrics")).text
    return {
        (sample.name, frozenset(sample.labels.items())): sample.value
        for family in text_string_to_metric_families(text)
        for sample in family.samples
    }


def _value(samples: Samples, name: str, **labels: str) -> float:
    return samples[(name, frozenset(labels.items()))]


async def test_redaction_is_configured_per_route(gateway: Any, mocks: Any) -> None:
    client, _ = gateway
    primary, _ = mocks

    assert (await _chat(client, "safe")).status_code == 200
    sent = primary.last.body["messages"][0]["content"]
    assert sent == "my email is [REDACTED:email] and my ssn is [REDACTED:ssn]"

    await _chat(client, "raw")
    assert primary.last.body["messages"][0]["content"] == PROMPT

    primary.reply = f"reach me at {SECRET}"
    response = await _chat(client, "out-only")
    assert primary.last.body["messages"][0]["content"] == PROMPT
    assert response.json()["choices"][0]["message"]["content"] == "reach me at [REDACTED:email]"


@pytest.mark.parametrize("model", ["safe", "raw"])
async def test_streamed_response_redaction(gateway: Any, mocks: Any, model: str) -> None:
    client, _ = gateway
    primary, _ = mocks
    primary.reply = f"reach me at {SECRET} ok"

    text = (await _chat(client, model, stream=True)).text
    events = [line[6:] for line in text.split("\n") if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    content = "".join(
        choice["delta"].get("content", "")
        for event in events[:-1]
        for choice in json.loads(event)["choices"]
    )
    expected = primary.reply if model == "raw" else "reach me at [REDACTED:email] ok"
    assert content == expected


async def test_upstream_error_detail_is_redacted(gateway: Any, mocks: Any) -> None:
    client, _ = gateway
    primary, _ = mocks
    primary.mode = "400-echo"
    response = await _chat(client, "out-only")
    assert response.status_code == 400
    assert SECRET not in response.text and "[REDACTED:email]" in response.text


async def test_metrics(gateway: Any, mocks: Any) -> None:
    client, _ = gateway
    primary, _ = mocks

    await _chat(client, "safe")
    await _chat(client, "safe", stream=True)
    primary.script = ["500"]
    await _chat(client, "safe")
    await _chat(client, "safe", tenant="someone-else")
    await _chat(client, "safe", tenant="broke")
    assert (await _chat(client, "safe", tenant="broke")).status_code == 429

    samples = await _samples(client)
    by_primary = {"tenant": "team-a", "model": "safe", "provider": "primary"}
    assert _value(samples, "tokens_total", **by_primary, type="input") >= 7
    assert _value(samples, "tokens_total", **by_primary, type="output") >= 3
    by_backup = {**by_primary, "provider": "backup"}
    assert _value(samples, "cost_usd_total", **by_backup) == pytest.approx((7 + 2 * 3) / 1e6)
    assert _value(samples, "fallback_total", model="safe", provider="backup") == 1
    assert _value(samples, "ttft_seconds_count", model="safe", provider="primary") == 1
    assert _value(samples, "budget_rejections_total", tenant="broke", dimension="tokens") == 1

    tenants = {dict(labels).get("tenant") for _, labels in samples}
    assert "other" in tenants and "someone-else" not in tenants


async def test_spans_follow_genai_conventions(gateway: Any, mocks: Any) -> None:
    client, exporter = gateway
    primary, _ = mocks
    primary.script = ["500"]
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    await client.post(
        "/v1/chat/completions",
        json={"model": "safe", "messages": [{"role": "user", "content": PROMPT}]},
        headers={"traceparent": f"00-{trace_id}-b7ad6b7169203331-01"},
    )

    failed, served = exporter.get_finished_spans()
    assert failed.status.status_code is StatusCode.ERROR
    assert failed.attributes["error.type"] == "upstream_error"
    assert served.name == "chat safe"
    assert format(served.context.trace_id, "032x") == trace_id
    assert served.attributes["gen_ai.operation.name"] == "chat"
    assert served.attributes["gen_ai.provider.name"] == "backup"
    assert served.attributes["gen_ai.usage.input_tokens"] == 7
    assert served.attributes["gen_ai.usage.output_tokens"] == 3
    assert served.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert served.attributes["llm_gate.fallback"] is True


@pytest.mark.parametrize("stream", [False, True])
async def test_prompt_and_output_never_reach_logs_spans_or_metrics(
    gateway: Any, mocks: Any, caplog: pytest.LogCaptureFixture, stream: bool
) -> None:
    client, exporter = gateway
    primary, _ = mocks
    primary.reply = "zanzibar-output"
    caplog.set_level(logging.DEBUG)

    # "raw" has redaction off, so this holds because content is never recorded at all.
    await _chat(client, "raw", stream=stream)

    spans = " ".join(span.to_json() for span in exporter.get_finished_spans())
    logs = " ".join(r.getMessage() for r in caplog.records if r.name.startswith("llm_gate"))
    recorded = logs + spans + (await client.get("/metrics")).text
    assert '"prompt_tokens":' in logs and spans
    for secret in (SECRET, "123-45-6789", "zanzibar"):
        assert secret not in recorded
