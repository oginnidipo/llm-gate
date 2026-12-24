"""Model-to-provider routing and upstream dispatch."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass

import httpx

from llm_gate.breaker import CircuitBreaker
from llm_gate.config import GatewayConfig, ProviderConfig, RouteConfig, provider_api_key

TENANT_HEADER = "x-tenant-id"
REQUEST_ID_HEADER = "x-request-id"

_TENANT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")

# Response headers that are safe and useful to relay from the upstream.
RELAYED_RESPONSE_HEADERS = ("retry-after", "x-request-id")


class InvalidHeader(Exception):
    def __init__(self, header: str, message: str) -> None:
        super().__init__(message)
        self.header = header
        self.message = message


class UnknownModel(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.model = model


@dataclass(frozen=True)
class RequestContext:
    """Caller identity and correlation data extracted from request headers."""

    tenant_id: str | None
    request_id: str


@dataclass(frozen=True)
class ResolvedRoute:
    public_model: str
    upstream_model: str
    provider_name: str
    provider: ProviderConfig
    is_fallback: bool = False

    @property
    def pricing_model(self) -> str:
        """A fallback may be a different model, so price what actually served the request."""
        return self.upstream_model if self.is_fallback else self.public_model


@dataclass
class UpstreamStream:
    """An open upstream streaming response. The caller must close it."""

    response: httpx.Response

    @property
    def status_code(self) -> int:
        return self.response.status_code

    @property
    def headers(self) -> httpx.Headers:
        return self.response.headers

    def iter_bytes(self) -> AsyncIterator[bytes]:
        # Decoded, so that a compressing upstream can still be inspected.
        return self.response.aiter_bytes()

    async def read(self) -> bytes:
        return await self.response.aread()

    async def close(self) -> None:
        await self.response.aclose()


def extract_context(headers: Mapping[str, str]) -> RequestContext:
    """Read tenant and request IDs from headers. Malformed values are rejected, not dropped."""
    tenant = headers.get(TENANT_HEADER)
    if tenant is not None and not _TENANT_ID.match(tenant):
        raise InvalidHeader(TENANT_HEADER, f"invalid {TENANT_HEADER} header")

    request_id = headers.get(REQUEST_ID_HEADER)
    if request_id is not None and not _REQUEST_ID.match(request_id):
        raise InvalidHeader(REQUEST_ID_HEADER, f"invalid {REQUEST_ID_HEADER} header")

    return RequestContext(tenant_id=tenant, request_id=request_id or uuid.uuid4().hex)


class Router:
    def __init__(
        self,
        config: GatewayConfig,
        client: httpx.AsyncClient,
        environ: Mapping[str, str],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._routes = config.route_table()
        self._client = client
        self._environ = environ
        self._clock = clock
        self._breakers: dict[tuple[str, str], CircuitBreaker] = {}

    @property
    def config(self) -> GatewayConfig:
        return self._config

    def routes(self) -> list[RouteConfig]:
        return list(self._config.routes)

    def candidates(self, model: str) -> list[ResolvedRoute]:
        """The primary target for a model followed by its fallbacks, in configured order."""
        route = self._routes.get(model)
        if route is None:
            raise UnknownModel(model)
        return [
            ResolvedRoute(
                public_model=route.model,
                upstream_model=target.upstream_model or route.model,
                provider_name=target.provider,
                provider=self._config.providers[target.provider],
                is_fallback=index > 0,
            )
            for index, target in enumerate([route, *route.fallbacks])
        ]

    def resolve(self, model: str) -> ResolvedRoute:
        """The primary target for a model."""
        return self.candidates(model)[0]

    def breaker(self, route: ResolvedRoute) -> CircuitBreaker:
        """One breaker per provider and upstream model, shared by every route that uses it."""
        key = (route.provider_name, route.upstream_model)
        breaker = self._breakers.get(key)
        if breaker is None:
            settings = route.provider.circuit_breaker
            breaker = self._breakers[key] = CircuitBreaker(
                settings.failure_threshold, settings.cooldown_seconds, self._clock
            )
        return breaker

    def upstream_headers(self, route: ResolvedRoute, ctx: RequestContext) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "accept": "*/*",
            REQUEST_ID_HEADER: ctx.request_id,
        }
        headers.update(route.provider.headers)
        key = provider_api_key(route.provider, self._environ)
        if key is not None:
            headers["authorization"] = f"Bearer {key}"
        return headers

    def upstream_payload(
        self, route: ResolvedRoute, payload: dict[str, object]
    ) -> dict[str, object]:
        body = dict(payload)
        body["model"] = route.upstream_model
        return body

    def _timeout(self, route: ResolvedRoute) -> httpx.Timeout:
        return httpx.Timeout(
            route.provider.timeout_seconds, connect=route.provider.connect_timeout_seconds
        )

    def _url(self, route: ResolvedRoute) -> str:
        return f"{route.provider.base_url}/chat/completions"

    async def complete(
        self, route: ResolvedRoute, payload: dict[str, object], ctx: RequestContext
    ) -> httpx.Response:
        return await self._client.post(
            self._url(route),
            json=self.upstream_payload(route, payload),
            headers=self.upstream_headers(route, ctx),
            timeout=self._timeout(route),
        )

    async def open_stream(
        self, route: ResolvedRoute, payload: dict[str, object], ctx: RequestContext
    ) -> UpstreamStream:
        request = self._client.build_request(
            "POST",
            self._url(route),
            json=self.upstream_payload(route, payload),
            headers=self.upstream_headers(route, ctx),
            timeout=self._timeout(route),
        )
        response = await self._client.send(request, stream=True)
        return UpstreamStream(response)
