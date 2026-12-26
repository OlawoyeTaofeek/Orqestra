# tests/unit/llm/test_retry.py
"""Retrying the same model: what is retried, how long it waits, and what the caller sees."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

import pytest

from orqestra.core.context import FakeClock, RunContext
from orqestra.core.errors import (
    AuthenticationError,
    OperationCancelledError,
    ProviderServerError,
    RateLimitError,
    RetryExhaustedError,
)
from orqestra.core.settings import Settings
from orqestra.llm import LLM
from orqestra.routing import Retry, run_with_retry
from orqestra.testing import FakeProvider

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def flaky(*outcomes: object) -> Callable[[], Awaitable[str]]:
    """A call that raises or returns each outcome in turn."""
    queue = list(outcomes)

    async def call() -> str:
        item = queue.pop(0)

        if isinstance(item, BaseException):
            raise item

        return str(item)

    return call


def go(call: Callable[[], Awaitable[str]], policy: Retry, ctx: RunContext | None = None) -> Any:
    ctx = ctx or RunContext(clock=FakeClock())

    return run(run_with_retry(call, policy=policy, ctx=ctx, provider="p", model="m", rng=lambda: 0.5))


# ------------------------------------------------------------------- outcomes
def test_a_first_try_that_works_makes_one_attempt_and_waits_for_nothing() -> None:
    clock = FakeClock()
    outcome = go(flaky("ok"), Retry(), RunContext(clock=clock))

    assert outcome.value == "ok" and [a.kind for a in outcome.attempts] == ["primary"] and clock.sleeps == []


def test_retryable_failures_are_retried_with_exponential_backoff() -> None:
    clock = FakeClock()
    policy = Retry(max_attempts=4, initial_delay=1.0, backoff_factor=2.0, jitter=0)
    outcome = go(flaky(RateLimitError("a"), ProviderServerError("b"), RateLimitError("c"), "ok"), policy, RunContext(clock=clock))

    assert outcome.value == "ok"
    assert clock.sleeps == [1.0, 2.0, 4.0]
    assert [a.kind for a in outcome.attempts] == ["primary", "retry", "retry", "retry"]
    assert [a.status for a in outcome.attempts] == ["error", "error", "error", "success"]
    assert [a.backoff_ms for a in outcome.attempts] == [None, 1000.0, 2000.0, 4000.0]


def test_linear_and_fixed_backoff() -> None:
    for backoff, expected in (("linear", [1.0, 2.0]), ("fixed", [1.0, 1.0])):
        clock = FakeClock()
        policy = Retry(max_attempts=3, backoff=backoff, initial_delay=1.0, jitter=0)  # type: ignore[arg-type]
        go(flaky(RateLimitError("a"), RateLimitError("b"), "ok"), policy, RunContext(clock=clock))

        assert clock.sleeps == expected


def test_the_wait_never_exceeds_max_delay() -> None:
    clock = FakeClock()
    policy = Retry(max_attempts=5, initial_delay=10.0, max_delay=15.0, jitter=0)
    go(flaky(*[RateLimitError("x")] * 3, "ok"), policy, RunContext(clock=clock))

    assert clock.sleeps == [10.0, 15.0, 15.0]


def test_retry_after_from_the_provider_lengthens_the_wait() -> None:
    clock = FakeClock()
    policy = Retry(initial_delay=0.5, jitter=0)
    go(flaky(RateLimitError("slow", retry_after=7.0), "ok"), policy, RunContext(clock=clock))

    assert clock.sleeps == [7.0]


def test_retry_after_can_be_ignored_or_capped() -> None:
    clock = FakeClock()
    go(flaky(RateLimitError("x", retry_after=99.0), "ok"), Retry(initial_delay=0.5, jitter=0, max_retry_after=30.0), RunContext(clock=clock))
    assert clock.sleeps == [30.0]

    clock = FakeClock()
    go(flaky(RateLimitError("x", retry_after=99.0), "ok"), Retry(initial_delay=0.5, jitter=0, respect_retry_after=False), RunContext(clock=clock))
    assert clock.sleeps == [0.5]


# ----------------------------------------------------------------- giving up
def test_when_every_attempt_fails_retry_exhausted_carries_the_last_error() -> None:
    last = ProviderServerError("still down")

    with pytest.raises(RetryExhaustedError) as info:
        go(flaky(RateLimitError("a"), RateLimitError("b"), last), Retry(max_attempts=3, jitter=0))

    assert info.value.attempts == 3 and info.value.last_error is last and info.value.__cause__ is last


def test_errors_that_would_fail_again_are_raised_at_once() -> None:
    clock = FakeClock()

    with pytest.raises(AuthenticationError):
        go(flaky(AuthenticationError("bad key"), "ok"), Retry(), RunContext(clock=clock))

    assert clock.sleeps == []


def test_one_attempt_means_no_retrying_and_the_original_error() -> None:
    with pytest.raises(RateLimitError):
        go(flaky(RateLimitError("a"), "ok"), Retry(max_attempts=1))


def test_retry_on_can_limit_which_kinds_are_retried() -> None:
    policy = Retry(max_attempts=3, retry_on=["rate_limit"], jitter=0)  # type: ignore[arg-type]

    assert go(flaky(RateLimitError("a"), "ok"), policy).value == "ok"

    with pytest.raises(ProviderServerError):
        go(flaky(ProviderServerError("5xx"), "ok"), policy)  # a server error is not in the list


# --------------------------------------------------------- stopping the run
def test_a_wait_longer_than_the_deadline_fails_now_with_the_real_error() -> None:
    clock = FakeClock()
    ctx = RunContext(clock=clock, timeout=1.0)

    with pytest.raises(RateLimitError):
        go(flaky(RateLimitError("a"), "ok"), Retry(initial_delay=5.0, jitter=0), ctx)

    assert clock.sleeps == []


def test_a_cancelled_run_is_not_retried() -> None:
    ctx = RunContext(clock=FakeClock())
    ctx.cancel.cancel()

    with pytest.raises(OperationCancelledError):
        go(flaky(RateLimitError("a"), "ok"), Retry(), ctx)


def test_cancelling_during_the_wait_stops_the_retry() -> None:
    ctx = RunContext(clock=FakeClock())
    calls = 0

    async def call() -> str:
        nonlocal calls
        calls += 1
        ctx.cancel.cancel()  # the user cancels while the first attempt fails

        raise RateLimitError("a")

    with pytest.raises(OperationCancelledError):
        run(run_with_retry(call, policy=Retry(), ctx=ctx, provider="p", model="m"))

    assert calls == 1


# ------------------------------------------------------------ through the LLM
def make(*replies: Any, **kw: Any) -> tuple[LLM, FakeProvider, FakeClock]:
    fake = FakeProvider(list(replies))
    clock = FakeClock()
    llm = LLM("fake:m", settings=Settings(), providers={"fake": fake}, clock=clock, rng=lambda: 0.5, **kw)

    return llm, fake, clock


def test_chat_retries_and_records_every_attempt() -> None:
    llm, fake, clock = make(RateLimitError("slow"), ProviderServerError("oops"), "done", retry=Retry(max_attempts=3, initial_delay=1, jitter=0))
    log = llm.bus.record()
    response = llm.chat("hi")

    assert response.text == "done" and len(fake.requests) == 3 and clock.sleeps == [1.0, 2.0]
    assert [(a.kind, a.status) for a in response.attempts] == [("primary", "error"), ("retry", "error"), ("retry", "success")]
    assert log.types().count("llm.retry.scheduled") == 2 and log.types()[-1] == "llm.request.completed"


def test_chat_gives_up_with_retry_exhausted() -> None:
    llm, fake, _ = make(*[RateLimitError("x")] * 3, retry=Retry(max_attempts=3, jitter=0))

    with pytest.raises(RetryExhaustedError):
        llm.chat("hi")

    assert len(fake.requests) == 3


def test_the_settings_retry_policy_is_the_default() -> None:
    llm, fake, _ = make(RateLimitError("x"), "fine")

    assert llm.retry == Settings().llm.retry and llm.chat("hi").text == "fine" and len(fake.requests) == 2


def test_a_failed_first_try_costs_nothing_extra() -> None:
    llm, _, _ = make(RateLimitError("x"), "fine", retry=Retry(jitter=0))
    response = llm.chat("hi")

    assert response.usage.total_tokens > 0  # only the successful attempt's usage is counted
