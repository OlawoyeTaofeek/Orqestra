"""The interfaces the Agent (sessions) and durable runs (checkpoints) will build on, and their in-memory versions."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

import orqestra as oq
from orqestra.core.protocols import BudgetStore, Checkpoint, Checkpointer, IdempotencyStore, SessionStore
from orqestra.stores import (
    InMemoryBudgetStore,
    InMemoryCheckpointer,
    InMemoryIdempotencyStore,
    InMemorySessionStore,
    SQLiteBudgetStore,
    SQLiteIdempotencyStore,
)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.mark.parametrize(
    ("make", "protocol"),
    [
        (InMemoryBudgetStore, BudgetStore),
        (InMemoryIdempotencyStore, IdempotencyStore),
        (InMemorySessionStore, SessionStore),
        (InMemoryCheckpointer, Checkpointer),
        ("sqlite-budget", BudgetStore),
        ("sqlite-idempotency", IdempotencyStore),
    ],
)
def test_every_store_implements_its_protocol(make: Any, protocol: type, tmp_path: Any) -> None:
    sqlite = {"sqlite-budget": SQLiteBudgetStore, "sqlite-idempotency": SQLiteIdempotencyStore}
    store = sqlite[make](tmp_path / "s.db") if isinstance(make, str) else make()

    assert isinstance(store, protocol) and oq.protocols.missing_members(store, protocol) == []


@pytest.mark.parametrize("store", [SQLiteBudgetStore, SQLiteIdempotencyStore])
def test_a_sqlite_store_refuses_an_in_memory_database(store: Any) -> None:
    with pytest.raises(ValueError, match="needs a file"):
        store(":memory:")


# ============================================================================
# SESSIONS
# ============================================================================


def test_a_session_grows_one_version_per_write() -> None:
    store = InMemorySessionStore()
    empty = run(store.load("user-42"))
    first = run(store.append("user-42", [oq.user("Where is my order?")], expected_version=empty.version))
    second = run(store.append("user-42", [oq.assistant("On its way.")], expected_version=first.version))

    assert (empty.version, first.version, second.version) == (0, 1, 2)
    assert [m.text for m in run(store.load("user-42")).messages] == ["Where is my order?", "On its way."]


def test_two_requests_on_one_session_cannot_both_write() -> None:
    store = InMemorySessionStore()
    seen_by_both = run(store.load("user-42")).version
    run(store.append("user-42", [oq.user("first message")], expected_version=seen_by_both))

    with pytest.raises(oq.errors.SessionConflictError, match="read version 0, now 1") as caught:
        run(store.append("user-42", [oq.user("second message")], expected_version=seen_by_both))

    assert caught.value.retryable and len(run(store.load("user-42")).messages) == 1


def test_simultaneous_writers_lose_nothing_when_they_retry() -> None:
    store = InMemorySessionStore()

    async def writer(n: int) -> None:
        while True:
            session = await store.load("busy")
            await asyncio.sleep(0)  # let another writer in between the read and the write

            try:
                await store.append("busy", [oq.user(f"message {n}")], expected_version=session.version)
                return
            except oq.errors.SessionConflictError:
                continue

    async def everyone() -> None:
        await asyncio.gather(*(writer(n) for n in range(20)))

    run(everyone())
    session = run(store.load("busy"))

    assert session.version == 20 and sorted(m.text for m in session.messages) == sorted(f"message {n}" for n in range(20))


def test_clearing_a_session_starts_it_again() -> None:
    store = InMemorySessionStore()
    run(store.append("s", [oq.user("hi")], expected_version=0))
    run(store.clear("s"))

    assert run(store.load("s")).version == 0


# ============================================================================
# CHECKPOINTS
# ============================================================================


def checkpoint(thread: str, number: int, **kw: Any) -> Checkpoint:
    return Checkpoint(id=f"cp{number}", thread_id=thread, step=number, state={"step": number}, created_at=datetime.now(UTC), **kw)


def test_the_latest_checkpoint_and_history_of_a_thread() -> None:
    saver = InMemoryCheckpointer()

    for number in range(3):
        run(saver.put(checkpoint("order-1", number, parent_id=f"cp{number - 1}" if number else None)))

    run(saver.put(checkpoint("order-2", 9)))

    assert run(saver.get("order-1")).id == "cp2"
    assert run(saver.get("order-1", "cp0")).state == {"step": 0}
    assert [c.id for c in run(saver.history("order-1"))] == ["cp2", "cp1", "cp0"]
    assert [c.id for c in run(saver.history("order-1", limit=1))] == ["cp2"]
    assert run(saver.get("order-1", "missing")) is None and run(saver.get("nobody")) is None


def test_saving_a_checkpoint_again_replaces_it() -> None:
    saver = InMemoryCheckpointer()
    run(saver.put(checkpoint("t", 1)))
    run(saver.put(checkpoint("t", 1).evolve(state={"edited": True})))

    assert [c.state for c in run(saver.history("t"))] == [{"edited": True}]


def test_deleting_a_thread_forgets_its_checkpoints() -> None:
    saver = InMemoryCheckpointer()
    run(saver.put(checkpoint("t", 1)))
    run(saver.delete("t"))

    assert run(saver.history("t")) == []
