"""Prometheus metrics and OpenTelemetry GenAI spans. Neither records prompt or output text.

Metric labels only take values from the gateway config or a fixed set. A tenant
ID is client supplied, so tenants without a config entry are reported as "other".
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from opentelemetry import context as otel_context
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    disable_created_metrics,
    generate_latest,
)

from llm_gate import __version__
from llm_gate.config import GatewayConfig
from llm_gate.models import Usage
from llm_gate.router import ResolvedRoute

disable_created_metrics()

TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
DEFAULT_TENANT = "default"
OTHER_TENANT = "other"


class Metrics:
    def __init__(self, config: GatewayConfig) -> None:
        self._tenants = frozenset(config.tenants) | {DEFAULT_TENANT}
        self.registry = CollectorRegistry()
        self.tokens = Counter(
            "tokens_total",
            "Tokens accounted for, by direction.",
            ("tenant", "model", "provider", "type"),
            registry=self.registry,
        )
        self.cost = Counter(
            "cost_usd_total",
            "Estimated spend in USD from the pricing table.",
            ("tenant", "model", "provider"),
            registry=self.registry,
        )
        self.ttft = Histogram(
            "ttft_seconds",
            "Streaming requests: time from dispatch to the first output delta from upstream.",
            ("model", "provider"),
            buckets=TTFT_BUCKETS,
            registry=self.registry,
        )
        self.fallbacks = Counter(
            "fallback_total",
            "Requests answered by a fallback target.",
            ("model", "provider"),
            registry=self.registry,
        )
        self.budget_rejections = Counter(
            "budget_rejections_total",
            "Requests rejected because a tenant budget was exhausted.",
            ("tenant", "dimension"),
            registry=self.registry,
        )

    def tenant_label(self, tenant_id: str | None) -> str:
        tenant = tenant_id or DEFAULT_TENANT
        return tenant if tenant in self._tenants else OTHER_TENANT

    def record_usage(
        self, tenant_id: str | None, route: ResolvedRoute, usage: Usage, cost_usd: float
    ) -> None:
        labels = (self.tenant_label(tenant_id), route.public_model, route.provider_name)
        self.tokens.labels(*labels, "input").inc(usage.prompt_tokens)
        self.tokens.labels(*labels, "output").inc(usage.completion_tokens)
        self.cost.labels(*labels).inc(cost_usd)

    def render(self) -> bytes:
        return generate_latest(self.registry)


def build_tracer_provider(environ: Mapping[str, str]) -> TracerProvider:
    """Spans are exported over OTLP/HTTP only when a standard OTLP endpoint variable is set."""
    name = environ.get("OTEL_SERVICE_NAME", "llm-gate")
    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: name}))
    if environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or environ.get(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    ):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        # The exporter reads endpoint, headers and timeout from os.environ itself.
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider


def incoming_context(headers: Mapping[str, str]) -> otel_context.Context:
    """Parent gateway spans on the caller's W3C traceparent, when there is one."""
    return TraceContextTextMapPropagator().extract(headers)


class GenAISpan:
    """One upstream attempt, using the OpenTelemetry GenAI semantic conventions."""

    def __init__(self, span: Span) -> None:
        self._span = span

    def set_usage(self, usage: Usage) -> None:
        self._span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
        self._span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)

    def set_response(
        self, response_id: Any, model: Any, finish_reasons: list[str]
    ) -> None:
        if isinstance(response_id, str):
            self._span.set_attribute("gen_ai.response.id", response_id)
        if isinstance(model, str):
            self._span.set_attribute("gen_ai.response.model", model)
        if finish_reasons:
            self._span.set_attribute("gen_ai.response.finish_reasons", finish_reasons)

    def fail(self, error_type: str) -> None:
        self._span.set_attribute("error.type", error_type)
        self._span.set_status(Status(StatusCode.ERROR))

    def end(self) -> None:
        self._span.end()


class Tracing:
    def __init__(self, provider: TracerProvider) -> None:
        self._tracer = provider.get_tracer("llm_gate", __version__)

    def start(
        self,
        route: ResolvedRoute,
        payload: Mapping[str, Any],
        tenant_id: str | None,
        parent: otel_context.Context,
    ) -> GenAISpan:
        url = urlsplit(route.provider.base_url)
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": route.provider_name,
            "gen_ai.request.model": route.upstream_model,
            "server.address": url.hostname or "",
            "server.port": url.port or (443 if url.scheme == "https" else 80),
            "llm_gate.route.model": route.public_model,
            "llm_gate.fallback": route.is_fallback,
            "llm_gate.tenant_id": tenant_id or DEFAULT_TENANT,
        }
        for key in ("max_tokens", "temperature", "top_p"):
            value = payload.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                attributes[f"gen_ai.request.{key}"] = value
        span = self._tracer.start_span(
            f"chat {route.upstream_model}",
            context=parent,
            kind=SpanKind.CLIENT,
            attributes=attributes,
        )
        return GenAISpan(span)
