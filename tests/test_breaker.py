from llm_gate.breaker import BreakerState, CircuitBreaker


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make(threshold: int = 3) -> tuple[CircuitBreaker, Clock]:
    clock = Clock()
    return CircuitBreaker(threshold, 30.0, clock), clock


def fail(breaker: CircuitBreaker, times: int = 1) -> None:
    for _ in range(times):
        permit = breaker.acquire()
        assert permit is not None
        breaker.record_failure(permit)


def test_opens_only_at_threshold() -> None:
    breaker, _ = make()
    fail(breaker, 2)
    assert breaker.state is BreakerState.CLOSED
    fail(breaker)
    assert breaker.state is BreakerState.OPEN
    assert breaker.acquire() is None
    assert breaker.retry_after() == 30.0


def test_success_resets_the_consecutive_count() -> None:
    breaker, _ = make()
    fail(breaker, 2)
    permit = breaker.acquire()
    assert permit is not None
    breaker.record_success(permit)
    fail(breaker, 2)
    assert breaker.state is BreakerState.CLOSED


def test_half_open_admits_one_probe_and_success_closes() -> None:
    breaker, clock = make()
    fail(breaker, 3)
    clock.now += 29.9
    assert breaker.acquire() is None
    clock.now += 0.1
    probe = breaker.acquire()
    assert probe is not None
    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.acquire() is None
    breaker.record_success(probe)
    assert breaker.state is BreakerState.CLOSED


def test_failed_probe_reopens_for_a_full_cooldown() -> None:
    breaker, clock = make()
    fail(breaker, 3)
    clock.now += 30
    fail(breaker)
    assert breaker.state is BreakerState.OPEN
    assert breaker.retry_after() == 30.0


def test_released_or_abandoned_probe_frees_the_slot() -> None:
    breaker, clock = make()
    fail(breaker, 3)
    clock.now += 30
    probe = breaker.acquire()
    assert probe is not None
    breaker.release(probe)
    assert breaker.acquire() is not None  # released: slot is free at once
    assert breaker.acquire() is None
    clock.now += 30
    assert breaker.acquire() is not None  # never reported: slot expires


def test_stale_results_are_ignored() -> None:
    breaker, clock = make()
    stale = breaker.acquire()
    assert stale is not None
    fail(breaker, 3)
    breaker.record_success(stale)
    assert breaker.state is BreakerState.OPEN
    clock.now += 30
    assert breaker.acquire() is not None
    breaker.record_success(stale)
    breaker.record_failure(stale)
    assert breaker.state is BreakerState.HALF_OPEN
