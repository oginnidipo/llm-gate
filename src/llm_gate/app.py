"""FastAPI application: /healthz, /v1/models, /v1/chat/completions."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry.sdk.trace import TracerProvider
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from llm_gate import __version__
from llm_gate.breaker import Permit
from llm_gate.config import GatewayConfig
from llm_gate.limits import AcquireDecision, BudgetExceeded, PolicyEnforcer, RateLimitExceeded
from llm_gate.models import (
    ChatCompletionRequest,
    ErrorResponse,
    HealthResponse,
    ModelCard,
    ModelList,
    UpstreamError,
    Usage,
    error_response,
)
from llm_gate.pricing import PricingTable, extract_completion_text, normalize_usage
from llm_gate.redaction import Redactor
from llm_gate.router import (
    RELAYED_RESPONSE_HEADERS,
    REQUEST_ID_HEADER,
    InvalidHeader,
    RequestContext,
    ResolvedRoute,
    Router,
    UnknownModel,
    UpstreamStream,
    extract_context,
)
from llm_gate.sse import SSERedactor
from llm_gate.telemetry import (
    GenAISpan,
    Metrics,
    Tracing,
    build_tracer_provider,
    incoming_context,
)

logger = logging.getLogger("llm_gate")

T = TypeVar("T")


class _SSEUsageCollector:
    """Passively inspects relayed SSE bytes to capture usage or delta text for accounting."""

    def __init__(self) -> None:
        self._buffer = ""
        self._usage: Usage | None = None
        self._delta_parts: list[str] = []
        self.has_output = False
        self.response_id: str | None = None
        self.response_model: str | None = None
        self.finish_reasons: list[str] = []

    def feed(self, chunk: bytes) -> None:
        self._buffer += chunk.decode("utf-8", errors="ignore")
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._process_line(line)

    def finish(self) -> tuple[Usage | None, str]:
        if self._buffer:
            self._process_line(self._buffer)
            self._buffer = ""
        return self._usage, "".join(self._delta_parts)

    def _process_line(self, line: str) -> None:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return
        payload = stripped[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except ValueError:
            return
        if not isinstance(obj, dict):
            return
        self.response_id = obj.get("id") or self.response_id
        self.response_model = obj.get("model") or self.response_model
        raw_usage = obj.get("usage")
        if raw_usage is not None:
            parsed = Usage.from_upstream(raw_usage)
            if parsed is not None:
                self._usage = parsed
        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                reason = choice.get("finish_reason")
                if isinstance(reason, str):
                    self.finish_reasons.append(reason)
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    # Tool calls and reasoning are output too, so they count for TTFT.
                    if any(value for key, value in delta.items() if key != "role"):
                        self.has_output = True
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        self._delta_parts.append(content)


def _json_error(
    status_code: int,
    message: str,
    *,
    error_type: str,
    code: str | None = None,
    param: str | None = None,
    request_id: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body: ErrorResponse = error_response(
        status_code, message, error_type=error_type, code=code, param=param
    )
    out_headers = dict(headers or {})
    if request_id:
        out_headers[REQUEST_ID_HEADER] = request_id
    return JSONResponse(body.model_dump(), status_code=status_code, headers=out_headers)


def _relay_headers(
    upstream: httpx.Headers,
    request_id: str,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    headers = {name: upstream[name] for name in RELAYED_RESPONSE_HEADERS if name in upstream}
    if extra:
        for k, v in extra.items():
            headers.setdefault(k, v)
    headers[REQUEST_ID_HEADER] = request_id
    return headers


def _log(event: str, ctx: RequestContext, route: ResolvedRoute | None, **fields: Any) -> None:
    record = {
        "event": event,
        "request_id": ctx.request_id,
        "tenant_id": ctx.tenant_id,
    }
    if route is not None:
        record["model"] = route.public_model
        record["provider"] = route.provider_name
    record.update(fields)
    logger.info(json.dumps(record, separators=(",", ":")))


def _translate_transport_error(exc: httpx.HTTPError, route: ResolvedRoute) -> UpstreamError:
    provider = route.provider_name
    if isinstance(exc, httpx.TimeoutException):
        return UpstreamError(
            504,
            f"upstream provider {provider!r} timed out",
            error_type="upstream_error",
            code="upstream_timeout",
        )
    if isinstance(exc, httpx.ConnectError):
        return UpstreamError(
            502,
            f"could not connect to upstream provider {provider!r}",
            error_type="upstream_error",
            code="upstream_unavailable",
        )
    return UpstreamError(
        502,
        f"upstream provider {provider!r} returned an invalid response",
        error_type="upstream_error",
        code="upstream_protocol_error",
    )


def _upstream_error_message(body: bytes) -> str | None:
    try:
        data = json.loads(body)
    except ValueError:
        return None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"]
        if isinstance(err, str):
            return err
    return None


def _translate_upstream_status(
    status: int, body: bytes, route: ResolvedRoute, redactor: Redactor
) -> UpstreamError:
    """Map an upstream error status to the client-facing error.

    4xx responses are the caller's problem and keep their status. 401/403 mean the
    gateway's own provider credentials were rejected, which the caller cannot fix,
    so they become 502 like other 5xx responses.
    """
    detail = _upstream_error_message(body)
    if detail:
        detail = redactor.text(detail)
    suffix = f": {detail}" if detail else ""
    if 400 <= status < 500 and status not in (401, 403):
        return UpstreamError(
            status,
            f"upstream provider {route.provider_name!r} rejected the request "
            f"with status {status}{suffix}",
            error_type="invalid_request_error",
            code="upstream_rejected_request",
        )
    return UpstreamError(
        502,
        f"upstream provider {route.provider_name!r} returned status {status}{suffix}",
        error_type="upstream_error",
        code="upstream_error",
    )


def _upstream_error_response(exc: UpstreamError, ctx: RequestContext) -> JSONResponse:
    return JSONResponse(
        exc.body.model_dump(),
        status_code=exc.status_code,
        headers={REQUEST_ID_HEADER: ctx.request_id},
    )


def create_app(
    config: GatewayConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    environ: Mapping[str, str] | None = None,
    clock: Callable[[], float] | None = None,
    tracer_provider: TracerProvider | None = None,
) -> FastAPI:
    env = os.environ if environ is None else environ

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(transport=transport) as client:
            app.state.router = Router(config, client, env, clock=clock or time.monotonic)
            provider = tracer_provider or build_tracer_provider(env)
            app.state.tracing = Tracing(provider)
            try:
                yield
            finally:
                # A provider passed in by the caller is the caller's to shut down.
                if tracer_provider is None:
                    provider.shutdown()

    app = FastAPI(title="llm-gate", version=__version__, lifespan=lifespan)
    app.state.config = config
    app.state.enforcer = PolicyEnforcer(config, clock=clock)
    app.state.pricing = PricingTable(config.pricing)
    app.state.metrics = Metrics(config)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _json_error(
            400, str(exc), error_type="invalid_request_error", code="invalid_request"
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
        return _json_error(exc.status_code, str(exc.detail), error_type=kind)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return HealthResponse(version=__version__).model_dump()

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        return Response(request.app.state.metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        try:
            ctx = extract_context(request.headers)
        except InvalidHeader as exc:
            return _json_error(
                400,
                exc.message,
                error_type="invalid_request_error",
                code="invalid_header",
                param=exc.header,
            )
        router: Router = request.app.state.router
        models = ModelList(
            data=[ModelCard(id=r.model, owned_by=r.provider) for r in router.routes()]
        )
        return JSONResponse(models.model_dump(), headers={REQUEST_ID_HEADER: ctx.request_id})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            ctx = extract_context(request.headers)
        except InvalidHeader as exc:
            return _json_error(
                400,
                exc.message,
                error_type="invalid_request_error",
                code="invalid_header",
                param=exc.header,
            )

        try:
            raw = await request.json()
        except ValueError:
            return _json_error(
                400,
                "request body is not valid JSON",
                error_type="invalid_request_error",
                code="invalid_json",
                request_id=ctx.request_id,
            )
        if not isinstance(raw, dict):
            return _json_error(
                400,
                "request body must be a JSON object",
                error_type="invalid_request_error",
                code="invalid_request",
                request_id=ctx.request_id,
            )
        try:
            parsed = ChatCompletionRequest.model_validate(raw)
        except ValidationError as exc:
            first = exc.errors()[0]
            param = ".".join(str(p) for p in first["loc"]) or None
            return _json_error(
                400,
                f"{param}: {first['msg']}" if param else first["msg"],
                error_type="invalid_request_error",
                code="invalid_request",
                param=param,
                request_id=ctx.request_id,
            )

        router: Router = request.app.state.router
        try:
            candidates = router.candidates(parsed.model)
        except UnknownModel as exc:
            return _json_error(
                404,
                f"model {exc.model!r} does not exist",
                error_type="invalid_request_error",
                code="model_not_found",
                param="model",
                request_id=ctx.request_id,
            )

        route = candidates[0]
        enforcer: PolicyEnforcer = request.app.state.enforcer
        pricing: PricingTable = request.app.state.pricing
        try:
            decision = enforcer.check_and_acquire(ctx.tenant_id)
        except RateLimitExceeded as exc:
            _log(
                "chat.completion.rejected",
                ctx,
                route,
                status=429,
                error="rate_limit_exceeded",
                dimension=exc.dimension,
                retry_after=exc.retry_after_seconds,
            )
            return _json_error(
                429,
                str(exc),
                error_type="rate_limit_error",
                code="rate_limit_exceeded",
                request_id=ctx.request_id,
                headers=exc.headers(),
            )
        except BudgetExceeded as exc:
            app.state.metrics.budget_rejections.labels(
                app.state.metrics.tenant_label(ctx.tenant_id), exc.dimension
            ).inc()
            _log(
                "chat.completion.rejected",
                ctx,
                route,
                status=429,
                error="budget_exceeded",
                dimension=exc.dimension,
                retry_after=exc.retry_after_seconds,
            )
            return _json_error(
                429,
                str(exc),
                error_type="insufficient_quota",
                code="budget_exceeded",
                request_id=ctx.request_id,
                headers=exc.headers(),
            )

        redaction = router.config.redaction_for_model(parsed.model)
        inbound = Redactor(redaction.entities if redaction and redaction.request else ())
        outbound = Redactor(redaction.entities if redaction and redaction.response else ())
        # Everything from here on (dispatch, token estimates) sees the redacted body.
        payload = inbound.json(raw) if inbound else raw

        call = _Call(
            router=router,
            candidates=candidates,
            payload=payload,
            ctx=ctx,
            enforcer=enforcer,
            pricing=pricing,
            decision=decision,
            redactor=outbound,
            metrics=request.app.state.metrics,
            tracing=request.app.state.tracing,
            trace_parent=incoming_context(request.headers),
        )
        if parsed.stream:
            return await _stream(call)
        return await _complete(call)

    return app


@dataclass(frozen=True)
class _Call:
    """An admitted chat completion request and the services it reports to."""

    router: Router
    candidates: list[ResolvedRoute]
    payload: dict[str, Any]
    ctx: RequestContext
    enforcer: PolicyEnforcer
    pricing: PricingTable
    decision: AcquireDecision
    redactor: Redactor  # response direction
    metrics: Metrics
    tracing: Tracing
    trace_parent: Any

    def account(self, route: ResolvedRoute, usage: Usage, span: GenAISpan) -> float:
        cost_usd = self.pricing.calculate_cost_usd(
            route.pricing_model, usage, upstream_model=route.upstream_model
        )
        self.enforcer.record_usage(
            self.ctx.tenant_id, total_tokens=usage.total_tokens, cost_usd=cost_usd
        )
        self.metrics.record_usage(self.ctx.tenant_id, route, usage, cost_usd)
        span.set_usage(usage)
        return cost_usd


@dataclass(frozen=True)
class _Failure:
    """One upstream attempt that did not produce a usable response."""

    response: Response
    status: int
    error: str | None
    upstream_status: int | None = None
    # True when the target is at fault, so it counts against its breaker and the
    # next target is tried. False when the request itself was rejected.
    retryable: bool = True


def _is_retryable_status(status: int) -> bool:
    # 401/403 mean this provider's key is bad; another target may still work.
    return status >= 500 or status in (401, 403, 408, 429)


def _transport_failure(
    exc: httpx.HTTPError, route: ResolvedRoute, ctx: RequestContext
) -> _Failure:
    err = _translate_transport_error(exc, route)
    return _Failure(_upstream_error_response(err, ctx), err.status_code, err.body.error.code)


def _status_failure(
    status: int, body: bytes, headers: httpx.Headers, route: ResolvedRoute, call: _Call
) -> _Failure:
    err = _translate_upstream_status(status, body, route, call.redactor)
    response = _upstream_error_response(err, call.ctx)
    if "retry-after" in headers:
        response.headers["retry-after"] = headers["retry-after"]
    return _Failure(
        response,
        err.status_code,
        err.body.error.code,
        upstream_status=status,
        retryable=_is_retryable_status(status),
    )


async def _dispatch(
    call: _Call,
    event: str,
    attempt: Callable[[ResolvedRoute], Awaitable[T | _Failure]],
) -> tuple[ResolvedRoute, Permit, GenAISpan, T] | Response:
    """Try each target in order, skipping open circuits.

    Returns the first success with its unresolved breaker permit and its open
    span, or the error response to send to the client.
    """
    router, candidates, ctx = call.router, call.candidates, call.ctx
    last_failure: _Failure | None = None
    for route in candidates:
        breaker = router.breaker(route)
        permit = breaker.acquire()
        if permit is None:
            _log(f"{event}.skipped", ctx, route, error="circuit_open")
            continue
        started = time.monotonic()
        span = call.tracing.start(route, call.payload, ctx.tenant_id, call.trace_parent)
        try:
            result = await attempt(route)
        except BaseException as exc:
            breaker.release(permit)
            span.fail(type(exc).__name__)
            span.end()
            raise
        if not isinstance(result, _Failure):
            if route.is_fallback:
                call.metrics.fallbacks.labels(route.public_model, route.provider_name).inc()
            return route, permit, span, result
        span.fail(result.error or "upstream_error")
        span.end()
        if result.retryable:
            breaker.record_failure(permit)
        else:
            breaker.record_success(permit)
        fields: dict[str, Any] = {"status": result.status, "error": result.error}
        if result.upstream_status is not None:
            fields["upstream_status"] = result.upstream_status
        _log(
            event, ctx, route, **fields, duration_ms=_ms(started), circuit=breaker.state.value
        )
        if not result.retryable:
            return result.response
        last_failure = result

    if last_failure is not None:
        return last_failure.response
    wait = min(router.breaker(route).retry_after() for route in candidates)
    return _json_error(
        503,
        f"no upstream is available for model {candidates[0].public_model!r}: circuit open",
        error_type="upstream_error",
        code="circuit_open",
        request_id=ctx.request_id,
        headers={"retry-after": str(max(1, math.ceil(wait)))},
    )


async def _complete(call: _Call) -> Response:
    started = time.monotonic()
    ctx, payload = call.ctx, call.payload

    async def attempt(
        route: ResolvedRoute,
    ) -> tuple[httpx.Response, dict[str, Any]] | _Failure:
        try:
            upstream = await call.router.complete(route, payload, ctx)
        except httpx.HTTPError as exc:
            return _transport_failure(exc, route, ctx)
        if upstream.status_code >= 400:
            return _status_failure(
                upstream.status_code, upstream.content, upstream.headers, route, call
            )
        try:
            data = upstream.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            err = UpstreamError(
                502,
                f"upstream provider {route.provider_name!r} returned a non-JSON response",
                error_type="upstream_error",
                code="upstream_protocol_error",
            )
            return _Failure(_upstream_error_response(err, ctx), 502, "upstream_protocol_error")
        return upstream, data

    outcome = await _dispatch(call, "chat.completion", attempt)
    if isinstance(outcome, Response):
        return outcome
    route, permit, span, (upstream, data) = outcome
    call.router.breaker(route).record_success(permit)

    raw_usage = Usage.from_upstream(data.get("usage"))
    usage = normalize_usage(
        raw_usage,
        payload=payload,
        completion_text=extract_completion_text(data),
    )
    cost_usd = call.account(route, usage, span)
    choices = data.get("choices")
    span.set_response(
        data.get("id"),
        data.get("model"),
        [
            choice["finish_reason"]
            for choice in (choices if isinstance(choices, list) else [])
            if isinstance(choice, dict) and isinstance(choice.get("finish_reason"), str)
        ],
    )
    span.end()

    _log(
        "chat.completion",
        ctx,
        route,
        status=200,
        duration_ms=_ms(started),
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cost_usd=cost_usd,
    )
    return JSONResponse(
        call.redactor.json(data) if call.redactor else data,
        status_code=upstream.status_code,
        headers=_relay_headers(upstream.headers, ctx.request_id, call.decision.headers()),
    )


async def _stream(call: _Call) -> Response:
    started = time.monotonic()
    ctx, payload = call.ctx, call.payload

    async def attempt(route: ResolvedRoute) -> tuple[UpstreamStream, float] | _Failure:
        dispatched = time.monotonic()
        try:
            stream = await call.router.open_stream(route, payload, ctx)
        except httpx.HTTPError as exc:
            return _transport_failure(exc, route, ctx)
        if stream.status_code < 400:
            return stream, dispatched
        try:
            body = await stream.read()
        except httpx.HTTPError:
            body = b""
        finally:
            await stream.close()
        return _status_failure(stream.status_code, body, stream.headers, route, call)

    result = await _dispatch(call, "chat.completion.stream", attempt)
    if isinstance(result, Response):
        return result
    route, permit, span, (stream, dispatched) = result
    breaker = call.router.breaker(route)

    headers = _relay_headers(stream.headers, ctx.request_id, call.decision.headers())
    headers["cache-control"] = "no-cache"
    headers["x-accel-buffering"] = "no"
    media_type = stream.headers.get("content-type", "text/event-stream")

    async def relay() -> AsyncIterator[bytes]:
        outcome = "client_disconnected"
        collector = _SSEUsageCollector()
        rewriter = SSERedactor(call.redactor) if call.redactor else None
        first_output_seen = False
        try:
            async for chunk in stream.iter_bytes():
                collector.feed(chunk)
                if not first_output_seen and collector.has_output:
                    first_output_seen = True
                    call.metrics.ttft.labels(route.public_model, route.provider_name).observe(
                        time.monotonic() - dispatched
                    )
                if rewriter is None:
                    yield chunk
                elif rewritten := rewriter.feed(chunk):
                    yield rewritten
            if rewriter is not None and (tail := rewriter.close()):
                yield tail
            outcome = "completed"
            breaker.record_success(permit)
        except httpx.HTTPError as exc:
            # Headers are already sent, so the failure can only be signalled in-band.
            # No fallback here: part of this response has already reached the client.
            # Text still held back for redaction is dropped, since it may be half a secret.
            outcome = type(exc).__name__
            breaker.record_failure(permit)
            err = _translate_transport_error(exc, route)
            yield f"data: {err.body.model_dump_json()}{chr(10)}{chr(10)}".encode()
        finally:
            if outcome == "client_disconnected":
                breaker.release(permit)
            raw_usage, delta_text = collector.finish()
            usage = normalize_usage(raw_usage, payload=payload, completion_text=delta_text)
            cost_usd = call.account(route, usage, span)
            span.set_response(
                collector.response_id, collector.response_model, collector.finish_reasons
            )
            if outcome != "completed":
                span.fail(outcome)
            span.end()
            _log(
                "chat.completion.stream",
                ctx,
                route,
                status=stream.status_code,
                outcome=outcome,
                duration_ms=_ms(started),
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cost_usd=cost_usd,
            )
            await stream.close()

    return StreamingResponse(relay(), media_type=media_type, headers=headers)


def _ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 1)


__all__ = ["create_app"]
