"""In-memory stores: the defaults behind the shared-state protocols.

They hold state for one process and are what a script, a notebook or a test
needs. Many workers sharing one budget or one idempotency record need a shared
store with the same behaviour (``orqestra.stores.SQLiteBudgetStore``,
``SQLiteIdempotencyStore``; Redis and Postgres later). Each class here is
thread-safe, and its check-and-write operations are atomic within the process.

Contents
--------
==========================  ==================================================
``InMemoryBudgetStore``     Budget counters and holds (``BudgetStore``)
``InMemoryIdempotencyStore`` Side-effect records by key (``IdempotencyStore``)
``InMemorySessionStore``    Conversations with a version check (``SessionStore``)
``InMemoryCheckpointer``    Saved run states by thread (``Checkpointer``)
==========================  ==================================================

This module imports other ``core`` modules only.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, TypeVar

from .errors import SessionConflictError
from .ids import new_id
from .messages import Message
from .protocols import Checkpoint, IdempotencyRecord, SessionRecord

__all__ = [
    "InMemoryBudgetStore",
    "InMemoryCheckpointer",
    "InMemoryIdempotencyStore",
    "InMemorySessionStore",
    "budget_fits",
]

_EPSILON = 1e-9  # float sums of prices must not refuse a call that fits exactly


def _utcnow() -> datetime:
    return datetime.now(UTC)


def budget_fits(used: Mapping[str, float], held: Mapping[str, float], amounts: Mapping[str, float], limits: Mapping[str, float]) -> bool:
    """Whether ``amounts`` can be added: used + held + amount <= limit for every limit.

    Shared by every ``BudgetStore`` so they all decide the same way.
    """
    for counter, limit in limits.items():
        if used.get(counter, 0.0) + held.get(counter, 0.0) + amounts.get(counter, 0.0) > limit + _EPSILON:
            return False

    return True


def _add(target: dict[str, float], amounts: Mapping[str, float]) -> None:
    for counter, value in amounts.items():
        if value:
            target[counter] = target.get(counter, 0.0) + float(value)


# ============================================================================
# BUDGET
# ============================================================================


_T = TypeVar("_T")


async def call_store(store: object, method: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
    """Call a budget or idempotency store from async code without blocking the event loop.

    The store protocols are synchronous, so they are simple to implement and ``Budget`` keeps plain properties. A
    store that does I/O (SQLite, a database) is called in a worker thread; the in-memory stores, which do none, are
    called directly. Every store Orqestra ships is thread-safe, and a store you write must be too.
    """
    if isinstance(store, (InMemoryBudgetStore, InMemoryIdempotencyStore)):
        return method(*args, **kwargs)

    return await asyncio.to_thread(method, *args, **kwargs)


class InMemoryBudgetStore:
    """Budget counters for one process. The default store of every ``Budget``.

    Args:
        monotonic: Time source for hold expiry (``time.monotonic`` by default).
    """

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._used: dict[str, dict[str, float]] = {}
        self._holds: dict[str, dict[str, tuple[dict[str, float], float]]] = {}
        self._monotonic = monotonic

    def _live_holds(self, name: str) -> dict[str, tuple[dict[str, float], float]]:
        holds = self._holds.setdefault(name, {})
        now = self._monotonic()

        for hold_id in [h for h, (_, expires) in holds.items() if expires <= now]:
            del holds[hold_id]

        return holds

    def _held(self, name: str) -> dict[str, float]:
        held: dict[str, float] = {}

        for amounts, _ in self._live_holds(name).values():
            _add(held, amounts)

        return held

    def reserve(
        self, name: str, amounts: Mapping[str, float], limits: Mapping[str, float], *, ttl_seconds: float
    ) -> str | None:
        with self._lock:
            if not budget_fits(self._used.get(name, {}), self._held(name), amounts, limits):
                return None

            hold = new_id("hold")
            self._live_holds(name)[hold] = ({k: float(v) for k, v in amounts.items()}, self._monotonic() + ttl_seconds)

            return hold

    def commit(self, name: str, used: Mapping[str, float], *, hold: str | None = None) -> None:
        with self._lock:
            if hold is not None:
                self._holds.get(name, {}).pop(hold, None)

            _add(self._used.setdefault(name, {}), used)

    def totals(self, name: str) -> tuple[dict[str, float], dict[str, float]]:
        with self._lock:
            return dict(self._used.get(name, {})), self._held(name)

    def reset(self, name: str) -> None:
        with self._lock:
            self._used.pop(name, None)
            self._holds.pop(name, None)

    def __repr__(self) -> str:
        return f"InMemoryBudgetStore(budgets={sorted(self._used)})"


# ============================================================================
# IDEMPOTENCY
# ============================================================================


class InMemoryIdempotencyStore:
    """Side-effect records for one process. The default store of every ``ToolExecutor``.

    Args:
        max_completed: Most completed records kept; the oldest are forgotten first.
            ``started`` records are never dropped: they may be unresolved actions.
        clock: Gives ``now()`` for the record times (the system clock by default).
    """

    def __init__(self, *, max_completed: int = 10_000, clock: Callable[[], datetime] = _utcnow) -> None:
        if max_completed < 1:
            raise ValueError("max_completed must be at least 1.")

        self._lock = threading.Lock()
        self._records: OrderedDict[str, IdempotencyRecord] = OrderedDict()
        self._max_completed = max_completed
        self._now = clock

    def claim(self, key: str, *, tool_name: str, arguments: Mapping[str, Any], run_id: str | None) -> IdempotencyRecord | None:
        with self._lock:
            existing = self._records.get(key)

            if existing is not None:
                return existing

            self._records[key] = IdempotencyRecord(
                key=key,
                tool_name=tool_name,
                status="started",
                arguments=dict(arguments),
                run_id=run_id,
                token=new_id("claim"),
                started_at=self._now(),
            )

            return None

    def take_over(self, key: str, *, token: str, run_id: str | None) -> IdempotencyRecord | None:
        with self._lock:
            existing = self._records.get(key)

            if existing is None or existing.status != "started" or existing.token != token:
                return None

            record = existing.evolve(token=new_id("claim"), run_id=run_id, started_at=self._now())
            self._records[key] = record

            return record

    def complete(self, key: str, result: Mapping[str, Any]) -> None:
        with self._lock:
            existing = self._records.pop(key, None)
            now = self._now()
            record = (
                existing.evolve(status="completed", result=dict(result), finished_at=now)
                if existing is not None
                else IdempotencyRecord(
                    key=key, tool_name="", status="completed", result=dict(result), token=new_id("claim"), started_at=now, finished_at=now
                )
            )
            self._records[key] = record  # most recently completed last
            self._trim()

    def release(self, key: str) -> None:
        with self._lock:
            self._records.pop(key, None)

    def get(self, key: str) -> IdempotencyRecord | None:
        with self._lock:
            return self._records.get(key)

    def unresolved(self) -> list[IdempotencyRecord]:
        """Every action still ``started``: in progress, or cut off and waiting for someone to resolve it."""
        with self._lock:
            return _unresolved(self._records)

    def _trim(self) -> None:
        completed = [k for k, r in self._records.items() if r.status == "completed"]

        for key in completed[: max(0, len(completed) - self._max_completed)]:
            del self._records[key]

    def __len__(self) -> int:
        return len(self._records)

    def __repr__(self) -> str:
        return f"InMemoryIdempotencyStore({len(self._records)} records)"


def default_idempotency_store() -> InMemoryIdempotencyStore:
    """The store used when none is given. Marked, so a side-effecting tool warns once that its records die with the process."""
    store = InMemoryIdempotencyStore()
    store._implicit = True  # type: ignore[attr-defined]

    return store


# ============================================================================
# SESSIONS
# ============================================================================


class InMemorySessionStore:
    """Conversations for one process, with the version check of ``SessionStore``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionRecord] = {}

    async def load(self, session_id: str) -> SessionRecord:
        with self._lock:
            return self._sessions.get(session_id) or SessionRecord(session_id=session_id)

    async def append(self, session_id: str, messages: Sequence[Message], *, expected_version: int) -> SessionRecord:
        with self._lock:
            current = self._sessions.get(session_id) or SessionRecord(session_id=session_id)

            if current.version != expected_version:
                raise SessionConflictError(
                    session_id=session_id, expected=expected_version, actual=current.version, backend="memory"
                )

            record = SessionRecord(
                session_id=session_id,
                messages=[*current.messages, *messages],
                version=current.version + 1,
                updated_at=_utcnow(),
            )
            self._sessions[session_id] = record

            return record

    async def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def __repr__(self) -> str:
        return f"InMemorySessionStore({len(self._sessions)} sessions)"


# ============================================================================
# CHECKPOINTS
# ============================================================================


class InMemoryCheckpointer:
    """Checkpoints for one process, newest last per thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._threads: dict[str, list[Checkpoint]] = {}

    async def put(self, checkpoint: Checkpoint) -> None:
        with self._lock:
            saved = self._threads.setdefault(checkpoint.thread_id, [])
            saved[:] = [c for c in saved if c.id != checkpoint.id]
            saved.append(checkpoint)

    async def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        with self._lock:
            saved = self._threads.get(thread_id, [])

            if checkpoint_id is None:
                return saved[-1] if saved else None

            return next((c for c in saved if c.id == checkpoint_id), None)

    async def history(self, thread_id: str, *, limit: int | None = None) -> list[Checkpoint]:
        with self._lock:
            newest_first = list(reversed(self._threads.get(thread_id, [])))

        return newest_first if limit is None else newest_first[:limit]

    async def delete(self, thread_id: str) -> None:
        with self._lock:
            self._threads.pop(thread_id, None)

    async def threads(self, *, limit: int = 100) -> list[Checkpoint]:
        """The latest checkpoint of each thread, most recently saved first."""
        with self._lock:
            latest = [saved[-1] for saved in self._threads.values() if saved]

        return sorted(latest, key=lambda c: c.created_at, reverse=True)[:limit]

    def __repr__(self) -> str:
        return f"InMemoryCheckpointer({len(self._threads)} threads)"


def _unresolved(records: Mapping[str, IdempotencyRecord]) -> list[IdempotencyRecord]:
    return sorted((r for r in records.values() if r.status == "started"), key=lambda r: r.started_at)
