"""Typed gateway configuration loaded from YAML.

Invalid configuration raises ConfigError. Nothing is defaulted silently:
unknown keys, unknown providers, duplicate routes, and missing provider
credentials all fail at load time.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
NL = chr(10)


class ConfigError(Exception):
    """Raised when a configuration file cannot be read or fails validation."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ServerConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: Literal["critical", "error", "warning", "info", "debug"] = "info"


class ProviderConfig(_Strict):
    """An upstream OpenAI-compatible API.

    api_key_env names the environment variable that holds the provider key.
    Keys are never written in the config file. Omit it for upstreams that need
    no authentication (for example a local model server).
    """

    base_url: str
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    connect_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("base_url must be an absolute http(s) URL")
        if parts.query or parts.fragment:
            raise ValueError("base_url must not contain a query string or fragment")
        return value.rstrip("/")

    @field_validator("api_key_env")
    @classmethod
    def _check_env_name(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_NAME.match(value):
            raise ValueError("api_key_env must be an environment variable name, not a key value")
        return value


class RouteConfig(_Strict):
    """Maps a public model name to a provider, optionally renaming the model upstream."""

    model: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    upstream_model: str | None = Field(default=None, min_length=1)


class GatewayConfig(_Strict):
    server: ServerConfig = Field(default_factory=ServerConfig)
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    routes: list[RouteConfig] = Field(min_length=1)

    @field_validator("providers")
    @classmethod
    def _check_provider_names(cls, value: dict[str, ProviderConfig]) -> dict[str, ProviderConfig]:
        for name in value:
            if not _NAME.match(name):
                raise ValueError(f"invalid provider name {name!r}")
        return value

    @model_validator(mode="after")
    def _check_routes(self) -> GatewayConfig:
        seen: set[str] = set()
        for route in self.routes:
            if route.provider not in self.providers:
                raise ValueError(
                    f"route {route.model!r} references unknown provider {route.provider!r}"
                )
            if route.model in seen:
                raise ValueError(f"duplicate route for model {route.model!r}")
            seen.add(route.model)
        return self

    def route_table(self) -> dict[str, RouteConfig]:
        return {route.model: route for route in self.routes}


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of keeping the last one."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> Any:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "<root>"
        lines.append(f"  {loc}: {err['msg']}")
    return NL.join(lines)


def parse_config(data: Any, *, source: str = "<config>") -> GatewayConfig:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{source}: top level must be a mapping")
    try:
        return GatewayConfig.model_validate(dict(data))
    except ValidationError as exc:
        raise ConfigError(
            f"{source}: invalid configuration{NL}{_format_validation_error(exc)}"
        ) from exc


def check_credentials(
    config: GatewayConfig, environ: Mapping[str, str], *, source: str = "<config>"
) -> None:
    missing = [
        f"  providers.{name}.api_key_env: environment variable {provider.api_key_env} is not set"
        for name, provider in config.providers.items()
        if provider.api_key_env is not None and not environ.get(provider.api_key_env)
    ]
    if missing:
        raise ConfigError(f"{source}: missing provider credentials{NL}" + NL.join(missing))


def load_config(path: str | Path, *, environ: Mapping[str, str] | None = None) -> GatewayConfig:
    """Load and validate a YAML config, and check that provider credentials are set."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc.strerror}") from exc
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{config_path}: invalid YAML: {exc}") from exc

    config = parse_config(data, source=str(config_path))
    check_credentials(config, os.environ if environ is None else environ, source=str(config_path))
    return config


def provider_api_key(provider: ProviderConfig, environ: Mapping[str, str]) -> str | None:
    if provider.api_key_env is None:
        return None
    return environ.get(provider.api_key_env) or None
