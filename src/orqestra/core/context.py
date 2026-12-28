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
                       threshold, an optional parent (a tenant budget above
                       a run budget) and a ``BudgetStore`` to share it between
                       workers. ``BudgetHold`` reserves one call's worst case.
``SideEffect``         A side-effecting tool call that happened, kept on the run
                       so it can be audited or undone.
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
* **Limits are reserved before work, not checked after.** Each model call
  reserves its worst-case cost and tokens before it is sent and settles to the
  real usage afterwards, so calls running in parallel cannot overspend: a budget
  is exceeded by at most the error of the prompt-size estimate. Tool calls are
  counted atomically before they run.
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
import inspect
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, TypeVar

from .errors import (
    AgentTimeoutError,
    BudgetExceededError,
    OperationCancelledError,
    PricingUnavailableError,
    RunStateError,
)
from .events import BudgetWarning, Event, EventBus
from .ids import idempotency_key, new_run_id, new_span_id, new_step_id, new_trace_id
from .messages import ToolCall
from .protocols import BudgetStore, Clock
from .usage import Usage

_R = TypeVar("_R")

__all__ = [
    "Budget",
    "BudgetHold",
    "CancellationToken",
    "FakeClock",
    "RunContext",
    "SideEffect",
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

_COUNTERS = ("cost_usd", "input_tokens", "output_tokens", "total_tokens", "llm_calls", "tool_calls")

UnpricedPolicy = Literal["block", "allow"]


def _does_io(budgets: list[Budget]) -> bool:
    """Whether any of these budgets keeps its counters somewhere that needs I/O (SQLite, a database)."""
    from .stores import InMemoryBudgetStore

    return any(not isinstance(budget.store, InMemoryBudgetStore) for budget in budgets)


async def _off_loop(io: bool, fn: Callable[..., _R], /, *args: Any, **kwargs: Any) -> _R:
    """Run a budget operation from async code: in a worker thread when its store does I/O, so the event loop never blocks."""
    if not io:
        return fn(*args, **kwargs)

    return await asyncio.to_thread(fn, *args, **kwargs)


class BudgetHold:
    """Money and tokens reserved for one model call, on a budget and every parent above it.

    ``LLM`` takes a hold before it sends a request and settles it with the real usage
    afterwards, so calls running in parallel cannot all spend the same remaining
    money. ``settle`` and ``release`` each act once; later calls do nothing.

    Attributes:
        cost_usd: The worst-case cost reserved (``None`` when the price is unknown).
        output_tokens: The output tokens reserved: the call must not ask for more.
    """

    __slots__ = ("_done", "_holds", "_spend", "cost_usd", "output_tokens")

    def __init__(self, holds: list[tuple[Budget, str | None]], *, cost_usd: float | None, output_tokens: int, spend: bool = False) -> None:
        self._holds = holds
        self._done = False
        self._spend = spend  # money for something that is not a model call (a paid search): no call or tokens counted
        self.cost_usd = cost_usd
        self.output_tokens = output_tokens

    def settle(self, usage: Usage) -> None:
        """Replace the reservation with what the call really used."""
        if self._done:
            return

        self._done = True
        amounts = {"cost_usd": usage.cost_usd or 0.0} if self._spend else _usage_amounts(usage)

        for budget, hold in self._holds:
            budget._commit(amounts, hold)

    def release(self) -> None:
        """Drop the reservation: the call did not happen or used nothing."""
        if self._done:
            return

        self._done = True

        for budget, hold in self._holds:
            if hold is not None:
                budget.store.commit(budget.name, {}, hold=hold)

    async def asettle(self, usage: Usage) -> None:
        """``settle`` from async code: a store that does I/O is called off the event loop."""
        await _off_loop(_does_io([budget for budget, _ in self._holds]), self.settle, usage)

    async def arelease(self) -> None:
        """``release`` from async code: a store that does I/O is called off the event loop."""
        await _off_loop(_does_io([budget for budget, _ in self._holds]), self.release)

    def __repr__(self) -> str:
        state = "done" if self._done else "held"
        cost = "unknown" if self.cost_usd is None else f"${self.cost_usd:.6f}"

        return f"BudgetHold({state}, cost={cost}, output_tokens={self.output_tokens})"


def _usage_amounts(usage: Usage) -> dict[str, float]:
    amounts: dict[str, float] = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
        "llm_calls": 1,
    }

    if usage.cost_usd is None:
        amounts["unpriced_calls"] = 1
    else:
        amounts["cost_usd"] = usage.cost_usd

    return amounts


class Budget:
    """Spending limits for a run, a user or a tenant. Thread-safe, and shareable between workers.

    Give a budget to a ``RunContext`` (or ``max_cost_usd=`` to an agent, which makes one). When a call could
    break a limit, it is refused with ``BudgetExceededError`` before anything is sent, so nothing is paid.

    Any limit left as ``None`` is unlimited. ``warn_at`` is the fraction of
    ``max_cost_usd`` at which one warning is produced.

    **Limits hold even for calls running at the same time.** Before each model call
    the client reserves its worst-case cost and tokens (the prompt's estimated size,
    and ``max_tokens`` or the model's output limit); the call is refused if that does
    not fit in what is left. After it, the reservation is replaced by the real usage.
    A call without ``max_tokens`` is given a ``max_tokens`` the budget can still pay
    for. So a budget is never exceeded by more than the error of the prompt-size
    estimate.

    A budget may have a ``parent`` (for example a tenant's monthly budget above a
    run's budget): usage is recorded on both and both limits are enforced.

    Args:
        max_cost_usd, max_input_tokens, max_output_tokens, max_total_tokens, max_llm_calls, max_tool_calls: Limits.
        warn_at: Fraction of ``max_cost_usd`` that triggers one ``BudgetWarning``.
        name: The budget's name. Required (and unique) when ``store`` is shared.
        parent: A budget above this one.
        store: Where the counters live (``BudgetStore``). One process by default; pass
            ``orqestra.stores.SQLiteBudgetStore`` (or Redis later) to share the budget between workers.
        unpriced: What to do with a call whose price is unknown when ``max_cost_usd`` is set:
            ``"block"`` (default: a limit that cannot be checked is not a limit) or ``"allow"``
            (count its tokens, not its cost).
        hold_ttl: Seconds after which a reservation left by a crashed worker stops counting.

    Example:
        ```python
        import orqestra as oq

        budget = oq.Budget(max_cost_usd=0.50, max_llm_calls=20)
        answer = oq.LLM("openai:gpt-4o-mini").chat("Hello!", context=oq.RunContext(budget=budget))
        print(budget.cost_usd, budget.llm_calls, budget.remaining())
        ```

        A customer's budget above each of their runs, shared by every worker through one database:

        ```python
        customer = oq.Budget(max_cost_usd=5, name="customer:ada", store=oq.stores.SQLiteBudgetStore("budgets.db"))
        run_budget = oq.Budget(max_cost_usd=0.10, parent=customer)   # spend counts on both
        ```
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
        store: BudgetStore | None = None,
        unpriced: UnpricedPolicy = "block",
        hold_ttl: float = 600.0,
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

        if unpriced not in ("block", "allow"):
            raise ValueError("unpriced must be 'block' or 'allow'.")

        if hold_ttl <= 0:
            raise ValueError("hold_ttl must be positive.")

        if store is not None and name == "run":
            raise ValueError(
                "A budget kept in a shared store needs its own name (for example name='tenant:acme' or "
                "name=f'user:{user_id}'), so it does not share counters with every other budget."
            )

        self.name = name
        self.parent = parent
        self.warn_at = warn_at
        self.max_cost_usd = max_cost_usd
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_total_tokens = max_total_tokens
        self.max_llm_calls = max_llm_calls
        self.max_tool_calls = max_tool_calls
        self.unpriced: UnpricedPolicy = unpriced
        self.hold_ttl = hold_ttl
        self.store: BudgetStore = store if store is not None else _local_store()
        self._lock = threading.Lock()
        self._warned = False

    # ------------------------------------------------------------- counters
    def _used(self) -> dict[str, float]:
        return self.store.totals(self.name)[0]

    @property
    def cost_usd(self) -> float:
        """Dollars spent (calls with an unknown price add nothing)."""
        return self._used().get("cost_usd", 0.0)

    @property
    def input_tokens(self) -> int:
        return int(self._used().get("input_tokens", 0))

    @property
    def output_tokens(self) -> int:
        return int(self._used().get("output_tokens", 0))

    @property
    def total_tokens(self) -> int:
        used = self._used()

        return int(used.get("input_tokens", 0) + used.get("output_tokens", 0))

    @property
    def llm_calls(self) -> int:
        return int(self._used().get("llm_calls", 0))

    @property
    def tool_calls(self) -> int:
        return int(self._used().get("tool_calls", 0))

    @property
    def unpriced_calls(self) -> int:
        """Model calls whose price was unknown (their cost is not in ``cost_usd``)."""
        return int(self._used().get("unpriced_calls", 0))

    def chain(self) -> list[Budget]:
        """This budget and every parent above it, nearest first."""
        budgets: list[Budget] = []
        budget: Budget | None = self

        while budget is not None:
            budgets.append(budget)
            budget = budget.parent

        return budgets

    # ------------------------------------------------------------ recording
    def _commit(self, amounts: Mapping[str, float], hold: str | None) -> None:
        self.store.commit(self.name, amounts, hold=hold)

    def record_usage(self, usage: Usage) -> None:
        """Add one model call's usage (also to the parent budget). Use a ``BudgetHold`` for calls you reserved."""
        amounts = _usage_amounts(usage)

        for budget in self.chain():
            budget._commit(amounts, None)

    def record_tool_call(self) -> None:
        """Count one tool call on this budget and its parents, atomically.

        Raises:
            BudgetExceededError: ``max_tool_calls`` is used up here or on a parent (nothing is counted then).
        """
        taken: list[tuple[Budget, str | None]] = []

        for budget in self.chain():
            limits = {} if budget.max_tool_calls is None else {"tool_calls": float(budget.max_tool_calls)}
            hold = budget.store.reserve(budget.name, {"tool_calls": 1}, limits, ttl_seconds=budget.hold_ttl) if limits else None

            if limits and hold is None:
                for done, done_hold in taken:
                    done.store.commit(done.name, {}, hold=done_hold)

                assert budget.max_tool_calls is not None
                raise BudgetExceededError(
                    f"Budget '{budget.name}' allows {budget.max_tool_calls} tool calls and they are used up.",
                    budget="tool_calls",
                    limit=float(budget.max_tool_calls),
                    used=float(budget.tool_calls),
                )

            taken.append((budget, hold))

        for budget, hold in taken:
            budget._commit({"tool_calls": 1}, hold)

    # ---------------------------------------------------------- reservation
    def _limit_map(self) -> dict[str, float]:
        return {name: float(limit) for name, limit, _ in self._limits() if limit is not None}

    def remaining(self) -> dict[str, float]:
        """What is left of every limit, after spending and live reservations, over this budget and its parents.

        Only limits that are set appear; the smallest value wins when a parent limits the same counter.
        """
        left: dict[str, float] = {}

        for budget in self.chain():
            limits = budget._limit_map()

            if not limits:
                continue

            used, held = budget.store.totals(budget.name)

            for counter, limit in limits.items():
                value = max(limit - used.get(counter, 0.0) - held.get(counter, 0.0), 0.0)
                left[counter] = min(value, left.get(counter, value))

        return left

    def blocks_unpriced(self) -> Budget | None:
        """The first budget in the chain that has a cost limit and refuses calls of unknown price, if any."""
        return next((b for b in self.chain() if b.max_cost_usd is not None and b.unpriced == "block"), None)

    def reserve(self, *, cost_usd: float | None, input_tokens: int, output_tokens: int, label: str = "") -> BudgetHold:
        """Reserve one model call's worst case on this budget and its parents, atomically.

        Args:
            cost_usd: The worst-case cost (``None``: the price is unknown).
            input_tokens: The prompt's estimated size.
            output_tokens: The most tokens the answer may use.
            label: Names the model in error messages.

        Raises:
            BudgetExceededError: It does not fit in what is left (nothing is reserved then).
            PricingUnavailableError: The price is unknown and a budget with a cost limit is set to ``unpriced="block"``.
        """
        if cost_usd is None and (strict := self.blocks_unpriced()) is not None:
            raise PricingUnavailableError(
                f"Budget '{strict.name}' has a cost limit, but the price of {label or 'this model'} is unknown, so the "
                "limit cannot be kept. Give the model a price (input_cost_per_mtok and output_cost_per_mtok), or create "
                "the budget with unpriced='allow' to count its tokens only."
            )

        amounts: dict[str, float] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "llm_calls": 1,
        }

        if cost_usd is not None:
            amounts["cost_usd"] = cost_usd

        holds: list[tuple[Budget, str | None]] = []

        for budget in self.chain():
            limits = budget._limit_map()
            limits.pop("tool_calls", None)
            hold = budget.store.reserve(budget.name, amounts, limits, ttl_seconds=budget.hold_ttl) if limits else None

            if limits and hold is None:
                for done, done_hold in holds:
                    if done_hold is not None:
                        done.store.commit(done.name, {}, hold=done_hold)

                raise budget._refusal(amounts, limits)

            holds.append((budget, hold))

        return BudgetHold(holds, cost_usd=cost_usd, output_tokens=output_tokens)

    def reserve_spend(self, cost_usd: float, *, label: str = "") -> BudgetHold:
        """Reserve money for something that is not a model call (a paid search or crawl), on this budget and its parents.

        Settle the hold with ``Usage(cost_usd=...)`` after the call, or release it if nothing was charged.

        Raises:
            BudgetExceededError: It does not fit in what is left (nothing is reserved then).
        """
        if cost_usd < 0:
            raise ValueError("cost_usd cannot be negative.")

        amounts = {"cost_usd": cost_usd}
        holds: list[tuple[Budget, str | None]] = []

        for budget in self.chain():
            limits = {key: value for key, value in budget._limit_map().items() if key == "cost_usd"}
            hold = budget.store.reserve(budget.name, amounts, limits, ttl_seconds=budget.hold_ttl) if limits else None

            if limits and hold is None:
                for done, done_hold in holds:
                    if done_hold is not None:
                        done.store.commit(done.name, {}, hold=done_hold)

                raise budget._refusal(amounts, limits, what=label or "this paid call")

            holds.append((budget, hold))

        return BudgetHold(holds, cost_usd=cost_usd, output_tokens=0, spend=True)

    def _refusal(self, amounts: Mapping[str, float], limits: Mapping[str, float], *, what: str = "") -> BudgetExceededError:
        used, held = self.store.totals(self.name)

        for counter in _COUNTERS:
            if counter not in limits:
                continue

            limit = limits[counter]
            taken = used.get(counter, 0.0) + held.get(counter, 0.0)

            if taken + amounts.get(counter, 0.0) <= limit + 1e-9:
                continue

            need = amounts.get(counter, 0.0)
            left = max(limit - taken, 0.0)

            if counter == "cost_usd":
                text = (
                    f"Budget '{self.name}' cannot cover this call: it may cost up to ${need:.6f} and ${left:.6f} is left of "
                    f"${limit:g} (spent ${used.get(counter, 0.0):.6f}, ${held.get(counter, 0.0):.6f} reserved by calls in progress). "
                    + (f"{what[:1].upper()}{what[1:]} was not sent; raise the limit to allow it." if what else "Lower max_tokens or raise the limit.")
                )
            else:
                text = (
                    f"Budget '{self.name}' cannot cover this call: {counter} would need {need:g} and {left:g} is left of {limit:g}."
                )

            return BudgetExceededError(text, budget=counter, limit=limit, used=used.get(counter, 0.0))

        return BudgetExceededError(f"Budget '{self.name}' cannot cover this call.")  # pragma: no cover - a store refused a fitting call

    def reset(self) -> None:
        """Forget everything this budget has spent and reserved (its parents keep theirs)."""
        self.store.reset(self.name)

        with self._lock:
            self._warned = False

    # ---------------------------------------------------------------- limits
    @property
    def remaining_cost_usd(self) -> float | None:
        """Cost still available (``None`` if no cost limit); never negative. Reservations are not subtracted."""
        if self.max_cost_usd is None:
            return None

        return max(self.max_cost_usd - self.cost_usd, 0.0)

    def _limits(self) -> list[tuple[str, float | None, float]]:
        used = self._used()

        return [
            ("cost_usd", self.max_cost_usd, used.get("cost_usd", 0.0)),
            ("input_tokens", self.max_input_tokens, used.get("input_tokens", 0.0)),
            ("output_tokens", self.max_output_tokens, used.get("output_tokens", 0.0)),
            ("total_tokens", self.max_total_tokens, used.get("input_tokens", 0.0) + used.get("output_tokens", 0.0)),
            ("llm_calls", self.max_llm_calls, used.get("llm_calls", 0.0)),
            ("tool_calls", self.max_tool_calls, used.get("tool_calls", 0.0)),
        ]

    def exceeded(self) -> tuple[str, float, float] | None:
        """``(limit name, limit, used)`` of the first limit reached, else ``None``.

        A limit counts as reached when usage is at or above it, so a budget of 3
        calls allows exactly 3. Parent budgets are included.
        """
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
        if self.max_cost_usd is None or self.max_cost_usd <= 0:
            return None

        spent = self.cost_usd

        with self._lock:
            if self._warned or spent < self.max_cost_usd * self.warn_at:
                return None

            self._warned = True

        return BudgetWarning(scope=self.name, limit_usd=self.max_cost_usd, spent_usd=spent)

    def snapshot(self) -> dict[str, Any]:
        """Current usage, reservations and limits as a JSON-safe dict."""
        used, held = self.store.totals(self.name)

        return {
            "name": self.name,
            "cost_usd": used.get("cost_usd", 0.0),
            "input_tokens": int(used.get("input_tokens", 0)),
            "output_tokens": int(used.get("output_tokens", 0)),
            "llm_calls": int(used.get("llm_calls", 0)),
            "tool_calls": int(used.get("tool_calls", 0)),
            "unpriced_calls": int(used.get("unpriced_calls", 0)),
            "reserved": {k: v for k, v in held.items() if v},
            "limits": {name: limit for name, limit, _ in self._limits() if limit is not None},
        }

    def __repr__(self) -> str:
        limits = {name: limit for name, limit, _ in self._limits() if limit is not None}

        return f"Budget({self.name!r}, cost_usd={self.cost_usd:.6f}, tokens={self.total_tokens}, limits={limits})"


def _local_store() -> BudgetStore:
    from .stores import InMemoryBudgetStore  # stores imports this module's siblings only; deferred to keep import order simple

    return InMemoryBudgetStore()


# ============================================================================
# RUN CONTEXT
# ============================================================================


@dataclass(frozen=True, slots=True)
class SideEffect:
    """One side-effecting tool call: what was done, with which key, and what came back.

    The tool executor records each one that completes on the run
    (``RunContext.side_effects``), and gives one to a tool's ``check`` and
    ``undo`` functions.

    Attributes:
        tool_name: The tool that acted.
        arguments: The arguments it acted with.
        idempotency_key: The key the action was (or will be) sent with.
        call_id: The model's tool call id.
        run_id: The run it belongs to.
        result: What the tool returned (``None`` when a ``check`` is still finding out).
    """

    tool_name: str
    arguments: Mapping[str, Any]
    idempotency_key: str
    call_id: str = ""
    run_id: str | None = None
    result: Any = None

    @property
    def undo_key(self) -> str:
        """The idempotency key to send with the reverse action, so an undo also happens once."""
        return f"{self.idempotency_key}:undo"


class _Shared:
    """State shared by a run's context and every span under it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.usage = Usage()
        self.step = 0
        self.step_id: str | None = None
        self.side_effects: list[SideEffect] = []


_CURRENT: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("orqestra_run_context", default=None)


class RunContext:
    """Everything one run carries: ids, events, clock, budget, cancellation and deadline.

    A run is one piece of work: a single model call, a tool loop, an agent with its whole team, or a chain.
    Every call inside it shares the run's budget, deadline and cancellation, and every event it emits carries
    the run's ids and ``attributes``. Agents and clients create a run for you; make one yourself when several
    calls must share a limit, or to carry a tenant and your own objects into tools.

    Pass it as ``context=`` to a call, or make it the active run for a block with ``activate()``: every call
    in the block that is not given a context then joins it.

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
        deps: Your application's own objects for this run (a database handle, the signed-in customer, a typed state
            object). Tools read it as ``ctx.deps``; it is never sent to the model and never put in events.
        secrets: Where tools get keys for this run, for apps where each customer brings their own: a function taking
            a variable name (``"TAVILY_API_KEY"``) and returning the key or ``None`` (it may be async). Shared by every
            span of the run; never sent to the model and never put in events. Read with ``await ctx.secret(name)``.

    Example:
        ```python
        import orqestra as oq

        llm = oq.LLM("openai:gpt-4o-mini")
        run = oq.RunContext(
            budget=oq.Budget(max_cost_usd=0.50, max_llm_calls=20),
            timeout=60,                           # seconds for the whole run
            attributes={"tenant": "shop-42"},     # stamped on every event
        )

        llm.chat("Hello!", context=run)
        with run.activate():                      # calls in this block join the run
            llm.chat("And goodbye.")

        print(run.budget.cost_usd, run.budget.llm_calls)   # both calls
        ```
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
        deps: Any = None,
        secrets: Callable[[str], Any] | None = None,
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
        self.deps = deps
        self.secrets = secrets
        self.started_at = self.clock.now()
        self._started = self.clock.monotonic()
        self._deadline = None if timeout is None else self._started + timeout
        self._shared = _Shared()

    # ------------------------------------------------------------- spans
    def child(self, *, timeout: float | None = None) -> RunContext:
        """A context for a nested span: new ``span_id`` whose parent is this span.

        Budget, usage total, cancellation, deadline, bus, clock and the step
        counter are shared with this context. ``timeout`` gives the nested part
        its own, shorter deadline (the earlier of the two applies).
        """
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive.")

        other = RunContext.__new__(RunContext)
        other.__dict__.update(self.__dict__)
        other.span_id = new_span_id()
        other.parent_span_id = self.span_id

        if timeout is not None:
            deadline = self.clock.monotonic() + timeout
            other._deadline = deadline if self._deadline is None else min(deadline, self._deadline)
            other.timeout = timeout

        return other

    async def secret(self, name: str) -> str | None:
        """The key ``name`` from this run's ``secrets`` resolver, or ``None`` (no resolver, or it has none)."""
        if self.secrets is None:
            return None

        value = self.secrets(name)

        if inspect.isawaitable(value):
            value = await value

        if value is None:
            return None

        text = value.get_secret_value() if hasattr(value, "get_secret_value") else str(value)

        return text.strip() or None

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

    def continue_from_step(self, step: int) -> None:
        """Set the step count of a resumed run to where it stopped, so step-based ids (tool idempotency keys) match."""
        if step < 0:
            raise ValueError("step cannot be negative.")

        with self._shared.lock:
            self._shared.step = max(self._shared.step, step)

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

    async def acheck(self) -> None:
        """``check`` from async code: a budget store that does I/O is read off the event loop."""
        self.cancel.raise_if_cancelled()

        if self.expired:
            raise AgentTimeoutError(timeout=self.timeout)

        if self.budget is not None:
            await _off_loop(self._budget_io(), self.budget.check)

    # --------------------------------------------------------------- usage
    @property
    def usage(self) -> Usage:
        """Total usage recorded for the run so far."""
        return self._shared.usage

    def record_usage(self, usage: Usage, *, hold: BudgetHold | None = None) -> Usage:
        """Add a model call's usage to the run total and the budget.

        ``hold`` is the call's reservation (from ``reserve``): it is settled with
        ``usage`` instead of adding it again. Emits a ``BudgetWarning`` the first
        time spend crosses the warning threshold. Returns the new run total.
        """
        with self._shared.lock:
            self._shared.usage = self._shared.usage + usage
            total = self._shared.usage

        if hold is not None:
            hold.settle(usage)
        elif self.budget is not None:
            self.budget.record_usage(usage)

        if self.budget is not None:
            warning = self.budget.consume_warning()

            if warning is not None:
                self.emit(warning)

        return total

    def reserve_spend(self, cost_usd: float, *, label: str = "") -> BudgetHold | None:
        """Reserve money for a paid call that is not a model call (``None`` when the run has no budget).

        Raises:
            BudgetExceededError: It does not fit in what is left.
        """
        if self.budget is None:
            return None

        return self.budget.reserve_spend(cost_usd, label=label)

    def record_spend(self, cost_usd: float, *, hold: BudgetHold | None = None) -> None:
        """Add money spent outside model calls (a paid search) to the run's usage and budget."""
        usage = Usage(cost_usd=cost_usd)

        with self._shared.lock:
            self._shared.usage = self._shared.usage + usage

        if hold is not None:
            hold.settle(usage)
        elif self.budget is not None:
            for budget in self.budget.chain():
                budget._commit({"cost_usd": cost_usd}, None)

    def reserve(self, *, cost_usd: float | None, input_tokens: int, output_tokens: int, label: str = "") -> BudgetHold | None:
        """Reserve one model call's worst case on the run's budget (``None`` when the run has no budget).

        Raises:
            BudgetExceededError, PricingUnavailableError: See ``Budget.reserve``.
        """
        if self.budget is None:
            return None

        return self.budget.reserve(cost_usd=cost_usd, input_tokens=input_tokens, output_tokens=output_tokens, label=label)

    def _budget_io(self) -> bool:
        return self.budget is not None and _does_io(self.budget.chain())

    async def areserve(self, *, cost_usd: float | None, input_tokens: int, output_tokens: int, label: str = "") -> BudgetHold | None:
        """``reserve`` from async code: a budget store that does I/O is called off the event loop."""
        return await _off_loop(self._budget_io(), self.reserve, cost_usd=cost_usd, input_tokens=input_tokens, output_tokens=output_tokens, label=label)

    async def areserve_spend(self, cost_usd: float, *, label: str = "") -> BudgetHold | None:
        """``reserve_spend`` from async code: a budget store that does I/O is called off the event loop."""
        return await _off_loop(self._budget_io(), self.reserve_spend, cost_usd, label=label)

    async def arecord_spend(self, cost_usd: float, *, hold: BudgetHold | None = None) -> None:
        """``record_spend`` from async code: a budget store that does I/O is called off the event loop."""
        await _off_loop(self._budget_io(), self.record_spend, cost_usd, hold=hold)

    async def arecord_usage(self, usage: Usage, *, hold: BudgetHold | None = None) -> Usage:
        """``record_usage`` from async code: the store is written off the event loop, the warning emitted on it."""
        with self._shared.lock:
            self._shared.usage = self._shared.usage + usage
            total = self._shared.usage

        budget = self.budget

        def write() -> BudgetWarning | None:  # the store work, in one hop off the loop
            if hold is not None:
                hold.settle(usage)
            elif budget is not None:
                budget.record_usage(usage)

            return budget.consume_warning() if budget is not None else None

        warning = await _off_loop(self._budget_io() or (hold is not None and _does_io([b for b, _ in hold._holds])), write)

        if warning is not None:
            self.emit(warning)  # events are emitted on the loop, never from the worker thread

        return total

    async def acount_tool_call(self) -> None:
        """Count one tool call on the run's budget from async code (``BudgetExceededError`` when ``max_tool_calls`` is used up)."""
        if self.budget is not None:
            await _off_loop(self._budget_io(), self.budget.record_tool_call)

    # --------------------------------------------------------- side effects
    @property
    def side_effects(self) -> tuple[SideEffect, ...]:
        """Side-effecting tool calls that completed in this run, oldest first."""
        with self._shared.lock:
            return tuple(self._shared.side_effects)

    def record_side_effect(self, effect: SideEffect) -> None:
        """Remember a side-effecting tool call that completed (the tool executor does this)."""
        with self._shared.lock:
            self._shared.side_effects.append(effect)

    def forget_side_effect(self, effect: SideEffect) -> None:
        """Drop ``effect`` from the record (it was undone)."""
        with self._shared.lock:
            self._shared.side_effects = [e for e in self._shared.side_effects if e is not effect]

    # --------------------------------------------------------------- tools
    def tool_context(
        self, call: ToolCall, *, attempt: int = 1, occurrence: int = 0, key: str | None = None, counted: bool = False
    ) -> ToolCallContext:
        """The context a tool receives for ``call``.

        The idempotency key depends on the run, step, tool, arguments and
        ``occurrence`` only, so it is identical on every retry and after a
        crash-resume. ``occurrence`` distinguishes identical parallel calls.
        ``key`` replaces it (a tool's own business key, such as ``refund:ORD-1``).
        ``counted=True`` means the caller already counted the call (``await acount_tool_call()``).

        Raises:
            BudgetExceededError: The budget's ``max_tool_calls`` is used up.
        """
        if self.budget is not None and not counted:
            self.budget.record_tool_call()

        if key is None:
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

    @property
    def deps(self) -> Any:
        """The run's ``deps``: your application's objects for this run (``None`` when none were given)."""
        return self._run.deps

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
