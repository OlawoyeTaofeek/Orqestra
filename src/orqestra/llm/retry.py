# src/orqestra/llm/retry.py
"""Retrying a failed call on the *same* model.

>>> llm = LLM("together:openai/gpt-oss-120b", retry=Retry(max_attempts=3, backoff="exponential"))

``Retry`` is the ``llm.retry`` section of ``llm.yml`` (one schema, so code and YAML agree):

* ``max_attempts``: total tries, the first one included (3 = one call plus two retries).
* ``backoff``: ``exponential`` (default), ``linear`` or ``fixed``; ``initial_delay``, ``backoff_factor``,
  ``max_delay`` and ``jitter`` shape the wait.
* ``respect_retry_after``: a provider's ``Retry-After`` raises the wait to at least that long
  (never more than ``max_retry_after``).
* ``retry_on``: ``auto`` retries exactly the errors that say they are retryable (rate limits, timeouts,
  dropped connections, 5xx); or list kinds such as ``[rate_limit, timeout]``.

What is *never* retried, whatever the settings: a cancelled run, an expired deadline, an exhausted
budget, and a wait that would outlast the deadline. A bad key, a refused request or an unsupported feature
is not retryable either, since the same call would fail the same way.

When every attempt fails with a retryable error, ``RetryExhaustedError`` is raised: ``.attempts`` is the
number of calls, ``.last_error`` the final failure (also its ``__cause__``). With ``max_attempts=1`` or a
non-retryable error, the original error is raised untouched.

A stream is retried only until its first content arrives; after that a second attempt would repeat what the caller has.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from orqestra.core.context import RunContext
from orqestra.core.errors import (
    AgentTimeoutError,
    BudgetExceededError,
    OperationCancelledError,
    RetryExhaustedError,
    error_from_exception,
)
from orqestra.core.events import ErrorInfo, LLMRetryScheduled
from orqestra.core.settings import RetrySettings
from orqestra.core.types import Attempt, AttemptKind

__all__ = ["Retry", "RetryOutcome", "run_with_retry"]

T = TypeVar("T")

Retry = RetrySettings
"""The retry policy. Same class as ``Settings().llm.retry``; see the module notes."""

NEVER_RETRIED = (OperationCancelledError, AgentTimeoutError, BudgetExceededError)
"""Errors that end a run, not a model: never retried and never answered by trying another model."""


@dataclass(slots=True)
class RetryOutcome(Generic[T]):
    """What ``run_with_retry`` returns: the value and one ``Attempt`` per try (the last one succeeded)."""

    value: T
    attempts: list[Attempt] = field(default_factory=list)


async def run_with_retry(
    call: Callable[[], Awaitable[T]],
    *,
    policy: RetrySettings,
    ctx: RunContext,
    provider: str,
    model: str,
    request_id: str | None = None,
    rng: Callable[[], float] = random.random,
    first_kind: AttemptKind = "primary",
    start_number: int = 1,
    record: list[Attempt] | None = None,
) -> RetryOutcome[T]:
    """Run ``call()`` and run it again after retryable failures, waiting as ``policy`` says.

    ``call`` is invoked afresh for every attempt (pass a function, not an awaitable already created).
    Waits use ``ctx.clock`` so tests with ``FakeClock`` take no real time, and they stop early when the
    run is cancelled.

    ``first_kind`` and ``start_number`` let a fallback target continue the numbering of earlier targets
    (its first try is a ``"fallback"`` attempt). ``record`` is a list every try is appended to, so the
    caller still has the failed tries when this raises.

    Raises:
        RetryExhaustedError: Every attempt failed with a retryable error and there was more than one attempt.
        Exception: The original error when it is not retryable, retries are off, or the run must stop.
    """
    attempts: list[Attempt] = record if record is not None else []
    first_index = len(attempts)
    waited_ms: float | None = None  # the wait that came before the current attempt

    for index in range(policy.max_attempts):
        number = start_number + index

        if index > 0:
            await ctx.acheck()

        started = ctx.clock.monotonic()
        kind: AttemptKind = first_kind if index == 0 else "retry"

        try:
            value = await call()
        except NEVER_RETRIED:
            raise
        except Exception as exc:
            error = error_from_exception(exc, provider=provider, model=model)
            duration = max(0.0, (ctx.clock.monotonic() - started) * 1000.0)

            failed = Attempt.from_error(error, number=number, provider=provider, model=model, kind=kind, duration_ms=duration, backoff_ms=waited_ms)

            if not policy.should_retry(error):
                attempts.append(failed)

                raise

            if index + 1 >= policy.max_attempts:
                attempts.append(failed)

                if policy.max_attempts == 1:
                    raise

                raise RetryExhaustedError(attempts=index + 1, last_error=error) from error

            delay = policy.delay_for(index + 1, retry_after=getattr(error, "retry_after", None), random_value=rng())
            remaining = ctx.remaining_seconds()

            attempts.append(failed)

            if remaining is not None and delay >= remaining:
                raise  # waiting would outlast the deadline: fail now with the real error

            waited_ms = delay * 1000.0
            ctx.emit(
                LLMRetryScheduled(
                    request_id=request_id or "",
                    provider=provider,
                    model=model,
                    attempt=index + 1,
                    delay_ms=delay * 1000.0,
                    error=ErrorInfo.from_exception(error),
                )
            )
            await _wait(ctx, delay)
        else:
            duration = max(0.0, (ctx.clock.monotonic() - started) * 1000.0)
            attempts.append(Attempt.success(number=number, provider=provider, model=model, kind=kind, duration_ms=duration, backoff_ms=waited_ms, request_id=request_id))

            return RetryOutcome(value, attempts[first_index:])

    raise AssertionError("unreachable: the loop returns or raises")  # pragma: no cover


async def _wait(ctx: RunContext, seconds: float) -> None:
    """Sleep on the run's clock, but wake up at once if the run is cancelled."""
    sleeper = asyncio.ensure_future(ctx.clock.sleep(seconds))
    waiter = asyncio.ensure_future(ctx.cancel.wait())

    try:
        await asyncio.wait({sleeper, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in (sleeper, waiter):
            if not task.done():
                task.cancel()

    ctx.check()
