"""FastAPI application: /healthz, /v1/models, /v1/chat/completions."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from llm_gate import __version__
from llm_gate.config import GatewayConfig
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
from llm_gate.router import (
    RELAYED_RESPONSE_HEADERS,
    REQUEST_ID_HEADER,
    InvalidHeader,
    RequestContext,
    ResolvedRoute,
    Router,
    UnknownModel,
    extract_context,
)

logger = logging.getLogger("llm_gate")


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


def _relay_headers(upstream: httpx.Headers, request_id: str) -> dict[str, str]:
    headers = {name: upstream[name] for name in RELAYED_RESPONSE_HEADERS if name in upstream}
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


def _translate_upstream_status(status: int, body: bytes, route: ResolvedRoute) -> UpstreamError:
    """Map an upstream error status to the client-facing error.

    4xx responses are the caller's problem and keep their status. 401/403 mean the
    gateway's own provider credentials were rejected, which the caller cannot fix,
    so they become 502 like other 5xx responses.
    """
    detail = _upstream_error_message(body)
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
) -> FastAPI:
    env = os.environ if environ is None else environ

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(transport=transport) as client:
            app.state.router = Router(config, client, env)
            yield

    app = FastAPI(title="llm-gate", version=__version__, lifespan=lifespan)
    app.state.config = config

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
            route = router.resolve(parsed.model)
        except UnknownModel as exc:
            return _json_error(
                404,
                f"model {exc.model!r} does not exist",
                error_type="invalid_request_error",
                code="model_not_found",
                param="model",
                request_id=ctx.request_id,
            )

        if parsed.stream:
            return await _stream(router, route, raw, ctx)
        return await _complete(router, route, raw, ctx)

    return app


async def _complete(
    router: Router, route: ResolvedRoute, payload: dict[str, Any], ctx: RequestContext
) -> Response:
    started = time.monotonic()
    try:
        upstream = await router.complete(route, payload, ctx)
    except httpx.HTTPError as exc:
        err = _translate_transport_error(exc, route)
        _log(
            "chat.completion",
            ctx,
            route,
            status=err.status_code,
            error=err.body.error.code,
            duration_ms=_ms(started),
        )
        return _upstream_error_response(err, ctx)

    if upstream.status_code >= 400:
        err = _translate_upstream_status(upstream.status_code, upstream.content, route)
        _log(
            "chat.completion",
            ctx,
            route,
            status=err.status_code,
            upstream_status=upstream.status_code,
            error=err.body.error.code,
            duration_ms=_ms(started),
        )
        resp = _upstream_error_response(err, ctx)
        if "retry-after" in upstream.headers:
            resp.headers["retry-after"] = upstream.headers["retry-after"]
        return resp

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
        _log(
            "chat.completion",
            ctx,
            route,
            status=502,
            error="upstream_protocol_error",
            duration_ms=_ms(started),
        )
        return _upstream_error_response(err, ctx)

    usage = Usage.from_upstream(data.get("usage"))
    _log(
        "chat.completion",
        ctx,
        route,
        status=200,
        duration_ms=_ms(started),
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
    )
    return JSONResponse(
        data,
        status_code=upstream.status_code,
        headers=_relay_headers(upstream.headers, ctx.request_id),
    )


async def _stream(
    router: Router, route: ResolvedRoute, payload: dict[str, Any], ctx: RequestContext
) -> Response:
    started = time.monotonic()
    try:
        stream = await router.open_stream(route, payload, ctx)
    except httpx.HTTPError as exc:
        err = _translate_transport_error(exc, route)
        _log(
            "chat.completion.stream",
            ctx,
            route,
            status=err.status_code,
            error=err.body.error.code,
            duration_ms=_ms(started),
        )
        return _upstream_error_response(err, ctx)

    if stream.status_code >= 400:
        try:
            body = await stream.read()
        except httpx.HTTPError:
            body = b""
        finally:
            await stream.close()
        err = _translate_upstream_status(stream.status_code, body, route)
        _log(
            "chat.completion.stream",
            ctx,
            route,
            status=err.status_code,
            upstream_status=stream.status_code,
            error=err.body.error.code,
            duration_ms=_ms(started),
        )
        resp = _upstream_error_response(err, ctx)
        if "retry-after" in stream.headers:
            resp.headers["retry-after"] = stream.headers["retry-after"]
        return resp

    headers = _relay_headers(stream.headers, ctx.request_id)
    headers["cache-control"] = "no-cache"
    headers["x-accel-buffering"] = "no"
    media_type = stream.headers.get("content-type", "text/event-stream")

    async def relay() -> AsyncIterator[bytes]:
        outcome = "completed"
        try:
            async for chunk in stream.iter_bytes():
                yield chunk
        except httpx.HTTPError as exc:
            # Headers are already sent, so the failure can only be signalled in-band.
            outcome = type(exc).__name__
            err = _translate_transport_error(exc, route)
            yield f"data: {err.body.model_dump_json()}{chr(10)}{chr(10)}".encode()
        finally:
            await stream.close()
            _log(
                "chat.completion.stream",
                ctx,
                route,
                status=stream.status_code,
                outcome=outcome,
                duration_ms=_ms(started),
            )

    return StreamingResponse(relay(), media_type=media_type, headers=headers)


def _ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 1)


__all__ = ["create_app"]
