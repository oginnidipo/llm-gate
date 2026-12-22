"""Unit tests for pricing, usage estimation, sliding-window rate limits, and budgets."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from llm_gate.config import ModelPricingConfig, parse_config
from llm_gate.limits import BudgetExceeded, PolicyEnforcer, RateLimitExceeded
from llm_gate.models import Usage
from llm_gate.pricing import PricingTable, estimate_prompt_tokens, normalize_usage


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _config(**extra: Any) -> Any:
    return parse_config(
        {
            "providers": {"p": {"base_url": "http://127.0.0.1:9999/v1"}},
            "routes": [{"model": "m", "provider": "p"}],
            **extra,
        }
    )


def test_pricing_table_defaults_and_overrides() -> None:
    table = PricingTable(
        {"custom-model": ModelPricingConfig(input_per_1m_usd=1.0, output_per_1m_usd=4.0)}
    )
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=500_000, total_tokens=1_500_000)

    # Custom override takes precedence
    assert table.calculate_cost_usd("custom-model", usage) == pytest.approx(3.0)
    # Built-in default pricing works by public model
    assert table.calculate_cost_usd("gpt-4o-mini", usage) == pytest.approx(0.45)
    # Upstream model fallback works when public model is an alias
    assert table.calculate_cost_usd(
        "my-alias", usage, upstream_model="anthropic/claude-sonnet-4"
    ) == pytest.approx(10.5)
    # Unknown model costs 0.0
    assert table.calculate_cost_usd("local-free", usage) == 0.0


def test_normalize_usage_uses_upstream_or_fallback() -> None:
    payload = {"messages": [{"role": "user", "content": "hello world from test"}]}
    exact = Usage(prompt_tokens=12, completion_tokens=8, total_tokens=0)
    normalized = normalize_usage(exact, payload=payload, completion_text="ignored")
    assert normalized.prompt_tokens == 12
    assert normalized.completion_tokens == 8
    assert normalized.total_tokens == 20

    fallback = normalize_usage(None, payload=payload, completion_text="short reply here")
    assert fallback.prompt_tokens == estimate_prompt_tokens(payload)
    assert fallback.prompt_tokens > 0
    assert fallback.completion_tokens > 0
    assert fallback.total_tokens == fallback.prompt_tokens + fallback.completion_tokens


def test_sliding_window_request_rate_limit() -> None:
    clock = FakeClock(100.0)
    cfg = _config(tenants={"t1": {"rate_limit": {"requests": 3, "window_seconds": 10.0}}})
    enforcer = PolicyEnforcer(cfg, clock=clock)

    d1 = enforcer.check_and_acquire("t1")
    assert d1.request_limit == 3
    assert d1.request_remaining == 2

    clock.advance(2.0)  # t=102
    d2 = enforcer.check_and_acquire("t1")
    assert d2.request_remaining == 1

    clock.advance(3.0)  # t=105
    d3 = enforcer.check_and_acquire("t1")
    assert d3.request_remaining == 0

    # 4th request at t=105 is rejected; oldest (t=100) expires at t=110 -> Retry-After 5
    with pytest.raises(RateLimitExceeded) as exc:
        enforcer.check_and_acquire("t1")
    assert exc.value.dimension == "requests"
    assert exc.value.retry_after_seconds == 5
    assert exc.value.headers()["retry-after"] == "5"
    assert exc.value.headers()["x-ratelimit-remaining-requests"] == "0"

    # Slide past t=100's expiry (t=110.1): only the first request expires, so 1 slot opens
    clock.advance(5.1)  # t=110.1
    d4 = enforcer.check_and_acquire("t1")
    assert d4.request_remaining == 0

    # Next request still blocked until t=102 expires at t=112
    with pytest.raises(RateLimitExceeded) as exc2:
        enforcer.check_and_acquire("t1")
    assert exc2.value.retry_after_seconds == 2


def test_sliding_window_token_rate_limit() -> None:
    clock = FakeClock(50.0)
    cfg = _config(tenants={"t1": {"rate_limit": {"tokens": 100, "window_seconds": 60.0}}})
    enforcer = PolicyEnforcer(cfg, clock=clock)

    enforcer.check_and_acquire("t1")
    enforcer.record_usage("t1", total_tokens=60, cost_usd=0.0)

    clock.advance(10.0)  # t=60
    enforcer.check_and_acquire("t1")
    enforcer.record_usage("t1", total_tokens=40, cost_usd=0.0)

    # Window total is 100 >= 100 -> rejected until t=110 (50s)
    with pytest.raises(RateLimitExceeded) as exc:
        enforcer.check_and_acquire("t1")
    assert exc.value.dimension == "tokens"
    assert exc.value.retry_after_seconds == 50

    # Advance past first event (t=110.5): 40 tokens remain, allowed again
    clock.advance(50.5)
    d = enforcer.check_and_acquire("t1")
    assert d.token_remaining == 60


def test_rolling_token_and_usd_budgets_and_tenant_isolation() -> None:
    clock = FakeClock(0.0)
    cfg = _config(
        tenants={
            "alpha": {"budget": {"max_tokens": 100, "max_usd": 0.50, "window_seconds": 300.0}},
            "beta": {"budget": {"max_tokens": 100, "max_usd": 0.50, "window_seconds": 300.0}},
        }
    )
    enforcer = PolicyEnforcer(cfg, clock=clock)

    enforcer.check_and_acquire("alpha")
    enforcer.record_usage("alpha", total_tokens=100, cost_usd=0.10)

    with pytest.raises(BudgetExceeded) as exc:
        enforcer.check_and_acquire("alpha")
    assert exc.value.dimension == "tokens"
    assert exc.value.retry_after_seconds == 300

    # Beta is completely unaffected
    enforcer.check_and_acquire("beta")
    enforcer.record_usage("beta", total_tokens=20, cost_usd=0.50)

    with pytest.raises(BudgetExceeded) as exc_usd:
        enforcer.check_and_acquire("beta")
    assert exc_usd.value.dimension == "usd"

    # After rolling window passes, both tenants can send requests again
    clock.advance(301.0)
    enforcer.check_and_acquire("alpha")
    enforcer.check_and_acquire("beta")
    assert enforcer.snapshot("alpha").budget_tokens == 0
    assert enforcer.snapshot("beta").budget_usd == 0.0


def test_budget_rejection_does_not_consume_rate_limit_slot() -> None:
    clock = FakeClock(10.0)
    cfg = _config(
        tenants={
            "t1": {
                "rate_limit": {"requests": 2, "window_seconds": 60.0},
                "budget": {"max_tokens": 10, "window_seconds": 5.0},
            }
        }
    )
    enforcer = PolicyEnforcer(cfg, clock=clock)

    enforcer.check_and_acquire("t1")  # uses 1 of 2 request slots
    enforcer.record_usage("t1", total_tokens=10, cost_usd=0.0)

    # Repeatedly rejected by budget
    for _ in range(5):
        with pytest.raises(BudgetExceeded):
            enforcer.check_and_acquire("t1")

    # Once budget window expires (t=16), the 2nd request rate-limit slot is still intact!
    clock.advance(6.0)
    decision = enforcer.check_and_acquire("t1")
    assert decision.request_remaining == 0


def test_enforcer_thread_safety() -> None:
    clock = FakeClock(1.0)
    cfg = _config(tenants={"t1": {"rate_limit": {"requests": 5, "window_seconds": 60.0}}})
    enforcer = PolicyEnforcer(cfg, clock=clock)

    allowed = 0
    rejected = 0
    counter_lock = threading.Lock()
    barrier = threading.Barrier(20)

    def worker() -> None:
        nonlocal allowed, rejected
        barrier.wait()
        try:
            enforcer.check_and_acquire("t1")
            with counter_lock:
                allowed += 1
        except RateLimitExceeded:
            with counter_lock:
                rejected += 1

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert allowed == 5
    assert rejected == 15
