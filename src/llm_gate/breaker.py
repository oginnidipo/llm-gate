"""Circuit breaker for upstream targets.

closed     requests flow; consecutive failures are counted.
open       requests are refused until the cooldown has passed.
half_open  one probe is admitted. Success closes the circuit, failure reopens it.

Every admitted request gets a Permit and reports back with it. A permit issued
before the last state change is ignored, so a slow request that started while
the circuit was closed cannot close or re-open it later.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class Permit:
    generation: int


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int,
        cooldown_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._state = BreakerState.CLOSED
        self._generation = 0
        self._failures = 0
        self._opened_at = 0.0
        self._probe_started_at: float | None = None

    @property
    def state(self) -> BreakerState:
        return self._state

    def acquire(self) -> Permit | None:
        """Return a permit if a request may be sent now, otherwise None."""
        with self._lock:
            now = self._clock()
            if self._state is BreakerState.OPEN:
                if now - self._opened_at < self._cooldown:
                    return None
                self._transition(BreakerState.HALF_OPEN)
            if self._state is BreakerState.HALF_OPEN:
                # A probe that never reports back must not wedge the circuit,
                # so its slot expires after one cooldown.
                started = self._probe_started_at
                if started is not None and now - started < self._cooldown:
                    return None
                self._probe_started_at = now
            return Permit(self._generation)

    def record_success(self, permit: Permit) -> None:
        with self._lock:
            if permit.generation != self._generation:
                return
            self._failures = 0
            if self._state is BreakerState.HALF_OPEN:
                self._transition(BreakerState.CLOSED)

    def record_failure(self, permit: Permit) -> None:
        with self._lock:
            if permit.generation != self._generation:
                return
            self._failures += 1
            if self._state is BreakerState.HALF_OPEN or self._failures >= self._threshold:
                self._opened_at = self._clock()
                self._transition(BreakerState.OPEN)

    def release(self, permit: Permit) -> None:
        """Give the permit back without a verdict, for example when the client went away."""
        with self._lock:
            if permit.generation == self._generation:
                self._probe_started_at = None

    def retry_after(self) -> float:
        """Seconds until the circuit may admit another request."""
        with self._lock:
            now = self._clock()
            if self._state is BreakerState.OPEN:
                return max(0.0, self._cooldown - (now - self._opened_at))
            if self._state is BreakerState.HALF_OPEN and self._probe_started_at is not None:
                return max(0.0, self._cooldown - (now - self._probe_started_at))
            return 0.0

    def _transition(self, state: BreakerState) -> None:
        self._state = state
        self._generation += 1
        self._failures = 0
        self._probe_started_at = None
