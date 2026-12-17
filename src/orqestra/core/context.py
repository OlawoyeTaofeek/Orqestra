"""Run context for the Orqestra SDK: the one object that travels with a run.

Everything that happens during a run (model calls, tool calls, retries,
guardrails) needs the same few things: *which run is this*, *where do I send
events*, *how much may I still spend*, *has someone cancelled*, *is the deadline
close*, *what time is it*. Passing six arguments through every function would
make the SDK unusable, so they live in one ``RunContext``.

Contents
--------
=====================  =========================================================
``RunContext``         Ids (run, trace, span, step), event bus, clock, budget,
                       cancellation and deadline for one run. ``child()`` /
                       ``span()`` make nested spans; ``check()`` enforces limits.
``ToolCallContext``    What a running tool sees: call id, attempt and a stable
                       idempotency key. Satisfies the ``ToolContext`` protocol.
``Budget``             Cost / token / call limits, thread-safe, with a warning
                       threshold and an optional parent (a tenant budget above
                       a run budget).
``CancellationToken``  Cooperative cancel signal with children and callbacks.
``SystemClock``        The real clock. ``FakeClock`` is a manual one for tests:
                       ``sleep`` advances time instantly, so retry-backoff tests
                       run in microseconds.
``current_run_context``  The ambient context (a ``contextvar``), so deep code such
                         as a provider adapter or a hook can emit events without
                         every signature carrying a context.
=====================  =========================================================

Design rules
------------
* **Limits are checked before work, not after.** ``check()`` runs before each
  model or tool call. The call that crosses a limit completes (its cost is
  already incurred); the next one is refused. A budget can therefore be exceeded
  by at most one call.
* **Spans share run state.** ``child()`` creates a new span id under the current
  one, but the budget, usage total, cancellation and step counter are shared, so
  parallel tool calls cannot each spend "the whole budget".
* **Unpriced usage is counted, not guessed.** If a call has no ``cost_usd``
  (pricing unknown) it adds tokens but no cost; ``Budget.unpriced_calls`` says how
  many, so a cost cap that cannot be enforced is visible rather than silent.
* **Deterministic time.** Anything that waits or measures uses the context's
  clock, never ``time`` directly.

This module imports only other ``core`` modules.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

from .errors import (
    AgentTimeoutError,
    BudgetExceededError,
    OperationCancelledError,
    RunStateError,
)
from .events import BudgetWarning, Event, EventBus
from .ids import idempotency_key, new_run_id, new_span_id, new_step_id, new_trace_id
from .messages import ToolCall
from .protocols import Clock
from .usage import Usage

__all__ = [
    "Budget",
    "CancellationToken",
    "FakeClock",
    "RunContext",
    "SystemClock",
    "ToolCallContext",
    "current_run_context",
    "emit_event",
    "require_run_context",
]

E = TypeVar("E", bound=Event)


# ============================================================================
# CLOCKS
# ============================================================================


class SystemClock:
    """The real clock (UTC wall time, monotonic durations, ``asyncio.sleep``)."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(seconds, 0.0))


class FakeClock:
    """A manual clock for tests. Time moves only when told to.

    ``sleep(n)`` advances the clock by ``n`` seconds and returns immediately
    (after yielding to the event loop), and records the request in ``sleeps``,
    so a test can assert on the exact backoff schedule without waiting.

    Example:
        >>> clock = FakeClock()
        >>> await clock.sleep(30)
        >>> clock.sleeps, clock.monotonic()
        ([30.0], 30.0)
    """

    def __init__(self, start: datetime | None = None) -> None:
        self._start = start or datetime(2026, 1, 1, tzinfo=UTC)
        self._elapsed = 0.0
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self._start + timedelta(seconds=self._elapsed)

    def monotonic(self) -> float:
        return self._elapsed

    def advance(self, seconds: float) -> None:
        """Move time forward."""
        if seconds < 0:
            raise ValueError("A clock cannot go backwards.")

        self._elapsed += seconds

    async def sleep(self, seconds: float) -> None:
        seconds = max(seconds, 0.0)
        self.sleeps.append(seconds)
        self.advance(seconds)
        await asyncio.sleep(0)


# ============================================================================
# CANCELLATION
# ============================================================================


class CancellationToken:
    """A cooperative cancel signal.

    The owner calls ``cancel()``; workers call ``raise_if_cancelled()`` between
    steps (or ``await token.wait()`` to be woken). Cancelling a token cancels all
    of its children, never its parent. Safe to use from any thread.
    """

    def __init__(self, parent: CancellationToken | None = None) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._reason: str | None = None
        self._callbacks: list[Callable[[], None]] = []
        self._children: list[CancellationToken] = []

        if parent is not None:
            parent._adopt(self)

    def _adopt(self, child: CancellationToken) -> None:
        with self._lock:
            already = self._event.is_set()

            if not already:
                self._children.append(child)

        if already:
            child.cancel(self._reason)

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        return self._reason

    def cancel(self, reason: str | None = None) -> None:
        """Signal cancellation (idempotent: the first reason wins)."""
        with self._lock:
            if self._event.is_set():
                return

            self._reason = reason
            self._event.set()
            callbacks, children = list(self._callbacks), list(self._children)
            self._callbacks.clear()

        for callback in callbacks:
            try:
                callback()
            except Exception:  # a broken callback must not stop the others
                pass

        for child in children:
            child.cancel(reason)

    def raise_if_cancelled(self) -> None:
        """Raise ``OperationCancelledError`` if cancelled."""
        if self._event.is_set():
            raise OperationCancelledError(self._reason or None)

    def on_cancel(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` on cancellation (immediately if already cancelled)."""
        with self._lock:
            if not self._event.is_set():
                self._callbacks.append(callback)

                return

        callback()

    def child(self) -> CancellationToken:
        """A token that is cancelled when this one is."""
        return CancellationToken(parent=self)

    async def wait(self) -> None:
        """Return when cancelled."""
        if self._event.is_set():
            return

        loop = asyncio.get_running_loop()
        done = asyncio.Event()

        def wake() -> None:
            loop.call_soon_threadsafe(done.set)

        self.on_cancel(wake)
        await done.wait()


# ============================================================================
# BUDGET
# ============================================================================


class Budget:
    """Spending limits for a run, a user or a tenant. Thread-safe.

    Any limit left as ``None`` is unlimited. ``warn_at`` is the fraction of
    ``max_cost_usd`` at which one warning is produced.

    A budget may have a ``parent`` (for example a tenant's monthly budget above a
    run's budget): usage is recorded on both and ``check()`` enforces both.

    Example:
        >>> budget = Budget(max_cost_usd=0.50, max_llm_calls=20)
        >>> ctx = RunContext(budget=budget)
    """

    def __init__(
        self,
        *,
        max_cost_usd: float | None = None,
        max_input_tokens: int | None = None,
        max_output_tokens: int | None = None,
        max_total_tokens: int | None = None,
        max_llm_calls: int | None = None,
        max_tool_calls: int | None = None,
        warn_at: float = 0.8,
        name: str = "run",
        parent: Budget | None = None,
    ) -> None:
        for label, value in (
            ("max_cost_usd", max_cost_usd),
            ("max_input_tokens", max_input_tokens),
            ("max_output_tokens", max_output_tokens),
            ("max_total_tokens", max_total_tokens),
            ("max_llm_calls", max_llm_calls),
            ("max_tool_calls", max_tool_calls),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{label} cannot be negative.")

        if not 0 < warn_at <= 1:
            raise ValueError("warn_at must be in (0, 1].")

        self.name = name
        self.parent = parent
        self.warn_at = warn_at
        self.max_cost_usd = max_cost_usd
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_total_tokens = max_total_tokens
        self.max_llm_calls = max_llm_calls
        self.max_tool_calls = max_tool_calls
        self._lock = threading.Lock()
        self.cost_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_calls = 0
        self.tool_calls = 0
        self.unpriced_calls = 0
        self._warned = False

    # ------------------------------------------------------------- recording
    def record_usage(self, usage: Usage) -> None:
        """Add one model call's usage (also to the parent budget)."""
        with self._lock:
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            self.llm_calls += 1

            if usage.cost_usd is None:
                self.unpriced_calls += 1
            else:
                self.cost_usd += usage.cost_usd

        if self.parent is not None:
            self.parent.record_usage(usage)

    def record_tool_call(self) -> None:
        with self._lock:
            self.tool_calls += 1

        if self.parent is not None:
            self.parent.record_tool_call()

    # ---------------------------------------------------------------- limits
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def remaining_cost_usd(self) -> float | None:
        """Cost still available (``None`` if no cost limit); never negative."""
        if self.max_cost_usd is None:
            return None

        return max(self.max_cost_usd - self.cost_usd, 0.0)

    def _limits(self) -> list[tuple[str, float | None, float]]:
        return [
            ("cost_usd", self.max_cost_usd, self.cost_usd),
            ("input_tokens", self.max_input_tokens, self.input_tokens),
            ("output_tokens", self.max_output_tokens, self.output_tokens),
            ("total_tokens", self.max_total_tokens, self.total_tokens),
            ("llm_calls", self.max_llm_calls, self.llm_calls),
            ("tool_calls", self.max_tool_calls, self.tool_calls),
        ]

    def exceeded(self) -> tuple[str, float, float] | None:
        """``(limit name, limit, used)`` of the first limit reached, else ``None``.

        A limit counts as reached when usage is at or above it, so a budget of 3
        calls allows exactly 3. Parent budgets are included.
        """
        with self._lock:
            for name, limit, used in self._limits():
                if limit is not None and used >= limit:
                    return name, float(limit), float(used)

        return self.parent.exceeded() if self.parent is not None else None

    def check(self) -> None:
        """Raise ``BudgetExceededError`` if any limit is reached."""
        hit = self.exceeded()

        if hit is not None:
            name, limit, used = hit

            raise BudgetExceededError(budget=name, limit=limit, used=used)

    def consume_warning(self) -> BudgetWarning | None:
        """A ``BudgetWarning`` the first time spend crosses ``warn_at`` of the cost limit, then ``None``."""
        with self._lock:
            if self._warned or self.max_cost_usd is None or self.max_cost_usd <= 0:
                return None

            if self.cost_usd < self.max_cost_usd * self.warn_at:
                return None

            self._warned = True

            return BudgetWarning(scope=self.name, limit_usd=self.max_cost_usd, spent_usd=self.cost_usd)

    def snapshot(self) -> dict[str, Any]:
        """Current usage and limits as a JSON-safe dict."""
        with self._lock:
            return {
                "name": self.name,
                "cost_usd": self.cost_usd,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls,
                "unpriced_calls": self.unpriced_calls,
                "limits": {name: limit for name, limit, _ in self._limits() if limit is not None},
            }

    def __repr__(self) -> str:
        limits = {name: limit for name, limit, _ in self._limits() if limit is not None}

        return f"Budget({self.name!r}, cost_usd={self.cost_usd:.6f}, tokens={self.total_tokens}, limits={limits})"


# ============================================================================
# RUN CONTEXT
# ============================================================================


class _Shared:
    """State shared by a run's context and every span under it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.usage = Usage()
        self.step = 0
        self.step_id: str | None = None


_CURRENT: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("orqestra_run_context", default=None)


class RunContext:
    """Everything one run carries: ids, events, clock, budget, cancellation, deadline.

    Args:
        run_id, trace_id: Generated when omitted.
        session_id: The conversation this run belongs to.
        agent: Name of the agent or flow.
        bus: Where events go (a fresh, subscriber-less ``EventBus`` by default).
        clock: Time source (``SystemClock`` by default; use ``FakeClock`` in tests).
        budget: Spending limits.
        cancel: Cancellation token (a new one by default).
        timeout: Seconds the whole run may take, measured on ``clock``.
        attributes: Labels stamped on every event (tenant, environment ...).

    Example:
        >>> ctx = RunContext(agent="support-bot", budget=Budget(max_cost_usd=1.0), timeout=60)
        >>> with ctx.activate():
        ...     ctx.check()                      # cancel / deadline / budget
        ...     with ctx.span() as span:         # nested span, own span_id
        ...         span.emit(LLMRequestStarted(request_id="req_1"))
    """

    def __init__(
        self,
        *,
        run_id: str | None = None,
        trace_id: str | None = None,
        session_id: str | None = None,
        agent: str | None = None,
        bus: EventBus | None = None,
        clock: Clock | None = None,
        budget: Budget | None = None,
        cancel: CancellationToken | None = None,
        timeout: float | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive.")

        self.run_id = run_id or new_run_id()
        self.trace_id = trace_id or new_trace_id()
        self.span_id = new_span_id()
        self.parent_span_id: str | None = None
        self.session_id = session_id
        self.agent = agent
        self.bus = bus if bus is not None else EventBus()
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.budget = budget
        self.cancel = cancel if cancel is not None else CancellationToken()
        self.timeout = timeout
        self.attributes: dict[str, Any] = dict(attributes or {})
        self.started_at = self.clock.now()
        self._started = self.clock.monotonic()
        self._deadline = None if timeout is None else self._started + timeout
        self._shared = _Shared()

    # ------------------------------------------------------------- spans
    def child(self) -> RunContext:
        """A context for a nested span: new ``span_id`` whose parent is this span.

        Budget, usage total, cancellation, deadline, bus, clock and the step
        counter are shared with this context.
        """
        other = RunContext.__new__(RunContext)
        other.__dict__.update(self.__dict__)
        other.span_id = new_span_id()
        other.parent_span_id = self.span_id

        return other

    @contextmanager
    def span(self) -> Iterator[RunContext]:
        """``child()`` made the ambient context for the duration of the block."""
        child = self.child()

        with child.activate():
            yield child

    @contextmanager
    def activate(self) -> Iterator[RunContext]:
        """Make this the ambient context (see ``current_run_context``) inside the block."""
        token = _CURRENT.set(self)

        try:
            yield self
        finally:
            _CURRENT.reset(token)

    # -------------------------------------------------------------- steps
    @property
    def step(self) -> int:
        """Number of steps begun so far in this run."""
        return self._shared.step

    @property
    def step_id(self) -> str | None:
        """Id of the current step (``None`` before the first ``begin_step``)."""
        return self._shared.step_id

    def begin_step(self) -> str:
        """Start a new step; returns its id. Events emitted afterwards carry it."""
        with self._shared.lock:
            self._shared.step += 1
            self._shared.step_id = new_step_id()

            return self._shared.step_id

    # -------------------------------------------------------------- events
    def emit(self, event: E) -> E:
        """Emit ``event`` stamped with this run's ids, span, step, agent and attributes.

        Values already set on the event win. Never raises because of a subscriber.
        """
        bound = self.bus.bind(
            run_id=self.run_id,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            session_id=self.session_id,
            step_id=self.step_id,
            agent=self.agent,
            attributes=self.attributes,
        )

        return bound.emit(event)

    # -------------------------------------------------------------- limits
    @property
    def elapsed(self) -> float:
        """Seconds since the run began."""
        return self.clock.monotonic() - self._started

    def remaining_seconds(self) -> float | None:
        """Seconds until the deadline (never negative); ``None`` if there is none."""
        if self._deadline is None:
            return None

        return max(self._deadline - self.clock.monotonic(), 0.0)

    @property
    def expired(self) -> bool:
        remaining = self.remaining_seconds()

        return remaining is not None and remaining <= 0

    def check(self) -> None:
        """Raise if the run must stop. Call before each model or tool call.

        Raises:
            OperationCancelledError: Cancelled.
            AgentTimeoutError: The deadline passed.
            BudgetExceededError: A budget limit is reached.
        """
        self.cancel.raise_if_cancelled()

        if self.expired:
            raise AgentTimeoutError(timeout=self.timeout)

        if self.budget is not None:
            self.budget.check()

    # --------------------------------------------------------------- usage
    @property
    def usage(self) -> Usage:
        """Total usage recorded for the run so far."""
        return self._shared.usage

    def record_usage(self, usage: Usage) -> Usage:
        """Add a model call's usage to the run total and the budget.

        Emits a ``BudgetWarning`` the first time spend crosses the warning
        threshold. Returns the new run total.
        """
        with self._shared.lock:
            self._shared.usage = self._shared.usage + usage
            total = self._shared.usage

        if self.budget is not None:
            self.budget.record_usage(usage)
            warning = self.budget.consume_warning()

            if warning is not None:
                self.emit(warning)

        return total

    # --------------------------------------------------------------- tools
    def tool_context(self, call: ToolCall, *, attempt: int = 1, occurrence: int = 0) -> ToolCallContext:
        """The context a tool receives for ``call``.

        The idempotency key depends on the run, step, tool, arguments and
        ``occurrence`` only, so it is identical on every retry and after a
        crash-resume. ``occurrence`` distinguishes identical parallel calls.
        """
        if self.budget is not None:
            self.budget.record_tool_call()

        key = idempotency_key(self.run_id, call.name, call.arguments, step=self.step, occurrence=occurrence)

        return ToolCallContext(self, call, key, attempt)

    def describe(self) -> dict[str, Any]:
        """JSON-safe summary for logs and debugging."""
        return {
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "agent": self.agent,
            "step": self.step,
            "elapsed": self.elapsed,
            "cancelled": self.cancel.cancelled,
            "usage": self.usage.to_dict(mode="json", exclude_defaults=True),
            "budget": self.budget.snapshot() if self.budget is not None else None,
        }

    def __repr__(self) -> str:
        return f"RunContext(run_id={self.run_id!r}, span_id={self.span_id!r}, agent={self.agent!r}, step={self.step})"


class ToolCallContext:
    """What one tool call sees. Satisfies the ``ToolContext`` protocol.

    Pass ``idempotency_key`` to any external system the tool changes (a payment
    API's idempotency header, a unique database column) so a retried call has no
    second effect.
    """

    __slots__ = ("_run", "attempt", "call", "idempotency_key")

    def __init__(self, run: RunContext, call: ToolCall, idempotency_key: str, attempt: int) -> None:
        self._run = run
        self.call = call
        self.idempotency_key = idempotency_key
        self.attempt = attempt

    @property
    def run_id(self) -> str | None:
        return self._run.run_id

    @property
    def call_id(self) -> str:
        return self.call.id

    @property
    def tool_name(self) -> str:
        return self.call.name

    @property
    def run(self) -> RunContext:
        """The enclosing run context (clock, cancellation, budget ...)."""
        return self._run

    def emit(self, event: Event) -> None:
        """Publish a custom event from inside the tool, stamped with the run's ids."""
        self._run.emit(event)

    def check(self) -> None:
        """Raise if the run was cancelled, timed out or ran out of budget.

        Long-running tools should call this between units of work.
        """
        self._run.check()

    def __repr__(self) -> str:
        return f"ToolCallContext(tool={self.tool_name!r}, call_id={self.call_id!r}, attempt={self.attempt})"


# ============================================================================
# AMBIENT CONTEXT
# ============================================================================


def current_run_context() -> RunContext | None:
    """The context activated by the innermost ``with ctx.activate()`` (or ``ctx.span()``), if any.

    Works across ``await`` and ``asyncio.create_task`` (tasks inherit the context
    they were created in).
    """
    return _CURRENT.get()


def require_run_context() -> RunContext:
    """Like ``current_run_context`` but raises when there is none.

    Raises:
        RunStateError: No run context is active.
    """
    ctx = _CURRENT.get()

    if ctx is None:
        raise RunStateError("No run context is active. Use `with ctx.activate():` or run inside an agent.")

    return ctx


def emit_event(event: E) -> E:
    """Emit ``event`` on the ambient run context, or do nothing if there is none.

    For library code (adapters, hooks, middleware) that should report what it
    does when run inside a traced run, and stay silent otherwise.
    """
    ctx = _CURRENT.get()

    return ctx.emit(event) if ctx is not None else event
