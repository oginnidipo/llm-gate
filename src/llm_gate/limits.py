"""Per-tenant sliding-window rate limiting and rolling-window budget enforcement."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from llm_gate.config import GatewayConfig

_USD_EPSILON = 1e-12


class RateLimitExceeded(Exception):
    """Raised when a tenant exceeds its sliding-window rate limit."""

    def __init__(
        self,
        *,
        tenant_id: str,
        dimension: Literal["requests", "tokens"],
        limit: int,
        window_seconds: float,
        retry_after_seconds: int,
        reset_seconds: float,
    ) -> None:
        self.tenant_id = tenant_id
        self.dimension = dimension
        self.limit = limit
        self.window_seconds = window_seconds
        self.retry_after_seconds = retry_after_seconds
        self.reset_seconds = reset_seconds
        super().__init__(
            f"tenant {tenant_id!r} exceeded {dimension} rate limit "
            f"({limit} per {window_seconds:g}s); retry after {retry_after_seconds}s"
        )

    def headers(self) -> dict[str, str]:
        return {
            "retry-after": str(self.retry_after_seconds),
            f"x-ratelimit-limit-{self.dimension}": str(self.limit),
            f"x-ratelimit-remaining-{self.dimension}": "0",
            f"x-ratelimit-reset-{self.dimension}": str(max(1, math.ceil(self.reset_seconds))),
        }


class BudgetExceeded(Exception):
    """Raised when a tenant exhausts its rolling token or USD budget."""

    def __init__(
        self,
        *,
        tenant_id: str,
        dimension: Literal["tokens", "usd"],
        limit: int | float,
        used: int | float,
        window_seconds: float,
        retry_after_seconds: int,
    ) -> None:
        self.tenant_id = tenant_id
        self.dimension = dimension
        self.limit = limit
        self.used = used
        self.window_seconds = window_seconds
        self.retry_after_seconds = retry_after_seconds
        if dimension == "usd":
            detail = f"${used:.6f} / ${limit:.6f} USD"
        else:
            detail = f"{used} / {limit} tokens"
        super().__init__(
            f"tenant {tenant_id!r} exceeded {dimension} budget "
            f"({detail} per {window_seconds:g}s); retry after {retry_after_seconds}s"
        )

    def headers(self) -> dict[str, str]:
        return {"retry-after": str(self.retry_after_seconds)}


@dataclass(frozen=True)
class AcquireDecision:
    """Rate limit metadata for an admitted request."""

    tenant_id: str
    request_limit: int | None = None
    request_remaining: int | None = None
    request_reset_seconds: float | None = None
    token_limit: int | None = None
    token_remaining: int | None = None
    token_reset_seconds: float | None = None

    def headers(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if self.request_limit is not None and self.request_remaining is not None:
            out["x-ratelimit-limit-requests"] = str(self.request_limit)
            out["x-ratelimit-remaining-requests"] = str(self.request_remaining)
            if self.request_reset_seconds is not None:
                out["x-ratelimit-reset-requests"] = str(
                    max(1, math.ceil(self.request_reset_seconds))
                )
        if self.token_limit is not None and self.token_remaining is not None:
            out["x-ratelimit-limit-tokens"] = str(self.token_limit)
            out["x-ratelimit-remaining-tokens"] = str(self.token_remaining)
            if self.token_reset_seconds is not None:
                out["x-ratelimit-reset-tokens"] = str(max(1, math.ceil(self.token_reset_seconds)))
        return out


@dataclass(frozen=True)
class TenantUsageSnapshot:
    """Point-in-time usage totals for a tenant within its active windows."""

    tenant_id: str
    window_requests: int
    window_rate_tokens: int
    budget_tokens: int
    budget_usd: float


@dataclass
class _TenantState:
    request_timestamps: deque[float] = field(default_factory=deque)
    token_rate_events: deque[tuple[float, int]] = field(default_factory=deque)
    budget_events: deque[tuple[float, int, float]] = field(default_factory=deque)


class PolicyEnforcer:
    """Thread-safe in-memory store for per-tenant rate limits and token/USD budgets."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._tenants: dict[str, _TenantState] = {}

    def _state(self, tenant_key: str) -> _TenantState:
        state = self._tenants.get(tenant_key)
        if state is None:
            state = _TenantState()
            self._tenants[tenant_key] = state
        return state

    @staticmethod
    def _prune_requests(events: deque[float], cutoff: float) -> None:
        while events and events[0] <= cutoff:
            events.popleft()

    @staticmethod
    def _prune_token_rate(events: deque[tuple[float, int]], cutoff: float) -> None:
        while events and events[0][0] <= cutoff:
            events.popleft()

    @staticmethod
    def _prune_budget(events: deque[tuple[float, int, float]], cutoff: float) -> None:
        while events and events[0][0] <= cutoff:
            events.popleft()

    @staticmethod
    def _retry_after(oldest_ts: float, window_seconds: float, now: float) -> tuple[int, float]:
        remaining = max(0.0, (oldest_ts + window_seconds) - now)
        return max(1, math.ceil(remaining)), remaining

    def check_and_acquire(self, tenant_id: str | None) -> AcquireDecision:
        """Enforce budgets and sliding-window rate limits before forwarding a request."""
        effective_tenant = tenant_id or "default"
        policy = self._config.policy_for_tenant(tenant_id)
        if policy is None:
            return AcquireDecision(tenant_id=effective_tenant)

        with self._lock:
            now = self._clock()
            state = self._state(effective_tenant)

            # 1. Check rolling-window budgets first so budget rejections don't burn rate slots.
            if policy.budget is not None:
                budget = policy.budget
                self._prune_budget(state.budget_events, now - budget.window_seconds)
                used_tokens = sum(tokens for _, tokens, _ in state.budget_events)
                used_usd = sum(cost for _, _, cost in state.budget_events)

                if budget.max_tokens is not None and used_tokens >= budget.max_tokens:
                    oldest = state.budget_events[0][0] if state.budget_events else now
                    retry_after, _ = self._retry_after(oldest, budget.window_seconds, now)
                    raise BudgetExceeded(
                        tenant_id=effective_tenant,
                        dimension="tokens",
                        limit=budget.max_tokens,
                        used=used_tokens,
                        window_seconds=budget.window_seconds,
                        retry_after_seconds=retry_after,
                    )

                if budget.max_usd is not None and used_usd >= budget.max_usd - _USD_EPSILON:
                    oldest = state.budget_events[0][0] if state.budget_events else now
                    retry_after, _ = self._retry_after(oldest, budget.window_seconds, now)
                    raise BudgetExceeded(
                        tenant_id=effective_tenant,
                        dimension="usd",
                        limit=budget.max_usd,
                        used=used_usd,
                        window_seconds=budget.window_seconds,
                        retry_after_seconds=retry_after,
                    )

            # 2. Check sliding-window rate limits (tokens, then requests).
            req_limit: int | None = None
            req_remaining: int | None = None
            req_reset: float | None = None
            tok_limit: int | None = None
            tok_remaining: int | None = None
            tok_reset: float | None = None

            if policy.rate_limit is not None:
                rl = policy.rate_limit
                cutoff = now - rl.window_seconds

                if rl.tokens is not None:
                    self._prune_token_rate(state.token_rate_events, cutoff)
                    used_rate_tokens = sum(tokens for _, tokens in state.token_rate_events)
                    if used_rate_tokens >= rl.tokens:
                        oldest = state.token_rate_events[0][0] if state.token_rate_events else now
                        retry_after, reset = self._retry_after(oldest, rl.window_seconds, now)
                        raise RateLimitExceeded(
                            tenant_id=effective_tenant,
                            dimension="tokens",
                            limit=rl.tokens,
                            window_seconds=rl.window_seconds,
                            retry_after_seconds=retry_after,
                            reset_seconds=reset,
                        )
                    tok_limit = rl.tokens
                    tok_remaining = max(0, rl.tokens - used_rate_tokens)
                    oldest_tok = state.token_rate_events[0][0] if state.token_rate_events else now
                    tok_reset = max(0.0, (oldest_tok + rl.window_seconds) - now)

                if rl.requests is not None:
                    self._prune_requests(state.request_timestamps, cutoff)
                    if len(state.request_timestamps) >= rl.requests:
                        oldest = state.request_timestamps[0]
                        retry_after, reset = self._retry_after(oldest, rl.window_seconds, now)
                        raise RateLimitExceeded(
                            tenant_id=effective_tenant,
                            dimension="requests",
                            limit=rl.requests,
                            window_seconds=rl.window_seconds,
                            retry_after_seconds=retry_after,
                            reset_seconds=reset,
                        )
                    state.request_timestamps.append(now)
                    req_limit = rl.requests
                    req_remaining = max(0, rl.requests - len(state.request_timestamps))
                    req_reset = max(0.0, (state.request_timestamps[0] + rl.window_seconds) - now)

            return AcquireDecision(
                tenant_id=effective_tenant,
                request_limit=req_limit,
                request_remaining=req_remaining,
                request_reset_seconds=req_reset,
                token_limit=tok_limit,
                token_remaining=tok_remaining,
                token_reset_seconds=tok_reset,
            )

    def record_usage(
        self,
        tenant_id: str | None,
        *,
        total_tokens: int,
        cost_usd: float,
    ) -> None:
        """Record post-request token usage and USD cost against the tenant's windows."""
        effective_tenant = tenant_id or "default"
        policy = self._config.policy_for_tenant(tenant_id)
        if policy is None:
            return

        tokens = max(0, total_tokens)
        cost = max(0.0, cost_usd)

        with self._lock:
            now = self._clock()
            state = self._state(effective_tenant)

            if policy.rate_limit is not None and policy.rate_limit.tokens is not None:
                self._prune_token_rate(
                    state.token_rate_events, now - policy.rate_limit.window_seconds
                )
                if tokens > 0:
                    state.token_rate_events.append((now, tokens))

            if policy.budget is not None:
                self._prune_budget(state.budget_events, now - policy.budget.window_seconds)
                if tokens > 0 or cost > 0:
                    state.budget_events.append((now, tokens, cost))

    def snapshot(self, tenant_id: str | None) -> TenantUsageSnapshot:
        """Return current active-window totals for a tenant."""
        effective_tenant = tenant_id or "default"
        policy = self._config.policy_for_tenant(tenant_id)
        with self._lock:
            now = self._clock()
            state = self._tenants.get(effective_tenant)
            if state is None or policy is None:
                return TenantUsageSnapshot(
                    tenant_id=effective_tenant,
                    window_requests=0,
                    window_rate_tokens=0,
                    budget_tokens=0,
                    budget_usd=0.0,
                )
            if policy.rate_limit is not None:
                cutoff = now - policy.rate_limit.window_seconds
                self._prune_requests(state.request_timestamps, cutoff)
                self._prune_token_rate(state.token_rate_events, cutoff)
            if policy.budget is not None:
                self._prune_budget(state.budget_events, now - policy.budget.window_seconds)
            return TenantUsageSnapshot(
                tenant_id=effective_tenant,
                window_requests=len(state.request_timestamps),
                window_rate_tokens=sum(t for _, t in state.token_rate_events),
                budget_tokens=sum(t for _, t, _ in state.budget_events),
                budget_usd=round(sum(c for _, _, c in state.budget_events), 12),
            )
