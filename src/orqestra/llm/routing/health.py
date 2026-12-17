# src/orqestra/llm/routing/health.py
"""Which models are currently worth trying.

A model that has just used up its retries is probably down or rate-limited; sending the next request to it
only adds delay. ``HealthTracker`` remembers recent failures per model and keeps a failing model out of the
rotation for ``cooldown`` seconds, then lets it back in.

>>> health = HealthTracker(clock)
>>> health.record_failure("cheap", error, cooldown=60)
>>> health.is_available("cheap")
False

What is tracked per model (``snapshot`` gives it as plain data for traces and the UI):

* consecutive failures, total failures and successes;
* when the cooldown ends and how long is left;
* the last error's type, code and message.

A success clears the consecutive count and the cooldown. A cooldown of 0 records failures but never
excludes the model. Time comes from the injected clock (``FakeClock`` in tests), and the tracker is safe
to share between threads.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from orqestra.core.models import OrqestraModel
from orqestra.core.protocols import Clock

__all__ = ["HealthSnapshot", "HealthTracker"]

_MESSAGE_LIMIT = 300


class HealthSnapshot(OrqestraModel):
    """One model's health at a moment, as plain data."""

    key: str
    available: bool = True
    consecutive_failures: int = 0
    total_failures: int = 0
    total_successes: int = 0
    cooldown_remaining_s: float = 0.0
    last_error_type: str | None = None
    last_error_code: str | None = None
    last_error_message: str | None = None


@dataclass(slots=True)
class _State:
    consecutive_failures: int = 0
    total_failures: int = 0
    total_successes: int = 0
    cooldown_until: float = 0.0
    last_error_type: str | None = None
    last_error_code: str | None = None
    last_error_message: str | None = None


class HealthTracker:
    """Per-model failure memory with cooldowns.

    Args:
        clock: The time source; only ``monotonic()`` is used.
    """

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._states: dict[str, _State] = {}
        self._lock = threading.Lock()

    # --------------------------------------------------------------- recording
    def record_success(self, key: str) -> None:
        """The model answered: forget its recent failures and end any cooldown."""
        with self._lock:
            state = self._states.setdefault(key, _State())
            state.total_successes += 1
            state.consecutive_failures = 0
            state.cooldown_until = 0.0

    def record_failure(
        self, key: str, error: BaseException | None = None, *, cooldown: float = 0.0
    ) -> None:
        """The model failed (after its retries): count it and, when ``cooldown`` > 0, pause it that long."""
        if cooldown < 0:
            raise ValueError("cooldown cannot be negative.")

        with self._lock:
            state = self._states.setdefault(key, _State())
            state.total_failures += 1
            state.consecutive_failures += 1

            if error is not None:
                state.last_error_type = type(error).__name__
                state.last_error_code = getattr(error, "code", None)
                state.last_error_message = str(error)[:_MESSAGE_LIMIT]

            if cooldown > 0:
                state.cooldown_until = self._clock.monotonic() + cooldown

    # ----------------------------------------------------------------- queries
    def cooldown_remaining(self, key: str) -> float:
        """Seconds until ``key`` may be tried again (0 when it is available)."""
        with self._lock:
            state = self._states.get(key)

            if state is None:
                return 0.0

            return max(0.0, state.cooldown_until - self._clock.monotonic())

    def is_available(self, key: str) -> bool:
        """True unless ``key`` is cooling down."""
        return self.cooldown_remaining(key) <= 0.0

    def snapshot(self, key: str) -> HealthSnapshot:
        """``key``'s health as plain data (an all-zero snapshot for a model never seen)."""
        with self._lock:
            state = self._states.get(key, _State())
            remaining = max(0.0, state.cooldown_until - self._clock.monotonic())

            return HealthSnapshot(
                key=key,
                available=remaining <= 0.0,
                consecutive_failures=state.consecutive_failures,
                total_failures=state.total_failures,
                total_successes=state.total_successes,
                cooldown_remaining_s=round(remaining, 3),
                last_error_type=state.last_error_type,
                last_error_code=state.last_error_code,
                last_error_message=state.last_error_message,
            )

    def snapshots(self) -> list[HealthSnapshot]:
        """Every model seen so far."""
        with self._lock:
            keys = list(self._states)

        return [self.snapshot(key) for key in keys]

    def reset(self, key: str | None = None) -> None:
        """Forget one model's history, or everything."""
        with self._lock:
            if key is None:
                self._states.clear()
            else:
                self._states.pop(key, None)
