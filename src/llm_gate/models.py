"""OpenAI-compatible request, usage, and error shapes.

Requests allow extra fields so provider-specific parameters pass through
unchanged. Responses are relayed as the upstream returned them.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False


class Usage(BaseModel):
    """Normalized token usage."""

    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @classmethod
    def from_upstream(cls, raw: Any) -> Usage | None:
        if not isinstance(raw, dict):
            return None
        try:
            return cls.model_validate(raw)
        except ValueError:
            return None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class ErrorDetail(BaseModel):
    message: str
    type: str
    param: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    """OpenAI-style error envelope: {"error": {...}}."""

    error: ErrorDetail


class UpstreamError(Exception):
    """An upstream call failed. Carries the status and error body to return to the client."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str,
        code: str,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = ErrorResponse(
            error=ErrorDetail(message=message, type=error_type, code=code)
        )
