"""Model-to-provider routing and upstream dispatch."""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass

import httpx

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
        return self.response.aiter_raw()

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
    ) -> None:
        self._config = config
        self._routes = config.route_table()
        self._client = client
        self._environ = environ

    @property
    def config(self) -> GatewayConfig:
        return self._config

    def routes(self) -> list[RouteConfig]:
        return list(self._config.routes)

    def resolve(self, model: str) -> ResolvedRoute:
        route = self._routes.get(model)
        if route is None:
            raise UnknownModel(model)
        return ResolvedRoute(
            public_model=route.model,
            upstream_model=route.upstream_model or route.model,
            provider_name=route.provider,
            provider=self._config.providers[route.provider],
        )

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
