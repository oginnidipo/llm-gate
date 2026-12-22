"""Model pricing table, USD cost accounting, and fallback token estimation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from llm_gate.config import ModelPricingConfig
from llm_gate.models import Usage

DEFAULT_MODEL_PRICING: dict[str, ModelPricingConfig] = {
    "gpt-4o": ModelPricingConfig(input_per_1m_usd=2.50, output_per_1m_usd=10.00),
    "gpt-4o-mini": ModelPricingConfig(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "gpt-4.1": ModelPricingConfig(input_per_1m_usd=2.00, output_per_1m_usd=8.00),
    "gpt-4.1-mini": ModelPricingConfig(input_per_1m_usd=0.40, output_per_1m_usd=1.60),
    "gpt-4.1-nano": ModelPricingConfig(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
    "claude-sonnet-4": ModelPricingConfig(input_per_1m_usd=3.00, output_per_1m_usd=15.00),
    "anthropic/claude-sonnet-4": ModelPricingConfig(
        input_per_1m_usd=3.00, output_per_1m_usd=15.00
    ),
}


class PricingTable:
    """Resolves per-model token pricing with config overrides over built-in defaults."""

    def __init__(self, overrides: Mapping[str, ModelPricingConfig] | None = None) -> None:
        self._overrides: dict[str, ModelPricingConfig] = dict(overrides or {})

    def resolve(
        self, public_model: str, upstream_model: str | None = None
    ) -> ModelPricingConfig | None:
        if public_model in self._overrides:
            return self._overrides[public_model]
        if upstream_model and upstream_model in self._overrides:
            return self._overrides[upstream_model]
        if public_model in DEFAULT_MODEL_PRICING:
            return DEFAULT_MODEL_PRICING[public_model]
        if upstream_model and upstream_model in DEFAULT_MODEL_PRICING:
            return DEFAULT_MODEL_PRICING[upstream_model]
        return None

    def calculate_cost_usd(
        self,
        public_model: str,
        usage: Usage,
        *,
        upstream_model: str | None = None,
    ) -> float:
        pricing = self.resolve(public_model, upstream_model)
        if pricing is None:
            return 0.0
        cost = (
            usage.prompt_tokens * pricing.input_per_1m_usd
            + usage.completion_tokens * pricing.output_per_1m_usd
        ) / 1_000_000.0
        return round(cost, 12)


def estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token fallback when upstream omits usage."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return ""


def estimate_prompt_tokens(payload: Mapping[str, Any]) -> int:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return 0
    total = 0
    for msg in messages:
        if isinstance(msg, Mapping):
            total += estimate_tokens(_extract_message_text(msg.get("content")))
    return max(1, total) if messages else 0


def extract_completion_text(response_data: Mapping[str, Any]) -> str:
    choices = response_data.get("choices")
    if not isinstance(choices, list):
        return ""
    parts: list[str] = []
    for choice in choices:
        if isinstance(choice, Mapping):
            message = choice.get("message")
            if isinstance(message, Mapping):
                text = _extract_message_text(message.get("content"))
                if text:
                    parts.append(text)
    return " ".join(parts)


def normalize_usage(
    upstream_usage: Usage | None,
    *,
    payload: Mapping[str, Any],
    completion_text: str,
) -> Usage:
    """Use upstream usage when available, otherwise fall back to text-based estimation."""
    if upstream_usage is not None:
        total = upstream_usage.total_tokens or (
            upstream_usage.prompt_tokens + upstream_usage.completion_tokens
        )
        return Usage(
            prompt_tokens=upstream_usage.prompt_tokens,
            completion_tokens=upstream_usage.completion_tokens,
            total_tokens=total,
        )
    prompt = estimate_prompt_tokens(payload)
    completion = estimate_tokens(completion_text)
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )
