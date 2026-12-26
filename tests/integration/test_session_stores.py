"""Every session store keeps the same promises: memory, SQLite, PostgreSQL and Redis.

PostgreSQL and Redis run against real servers when these are set (skipped otherwise):

    OQTEST_POSTGRES=postgresql://postgres:oqtest@localhost:55432/oq
    OQTEST_REDIS=redis://localhost:56379/0

    docker run -d --rm --name oq-test-pg -e POSTGRES_PASSWORD=oqtest -e POSTGRES_DB=oq -p 55432:5432 postgres:16-alpine
    docker run -d --rm --name oq-test-redis -p 56379:6379 redis:7-alpine
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

import orqestra as oq
from orqestra.agents.session import save_session
from orqestra.errors import SessionConflictError, StorageConnectionError
from orqestra.messages import AIMessage, SystemMessage, ToolCall, user
from orqestra.stores import InMemorySessionStore, SQLiteSessionStore
from orqestra.testing import FakeClock, FakeProvider

POSTGRES = os.environ.get("OQTEST_POSTGRES")
REDIS = os.environ.get("OQTEST_REDIS")
KINDS = ["memory", "sqlite", "postgres", "redis"]

Factory = Callable[[], Any]


@pytest.fixture(params=KINDS)
async def make_store(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Factory]:
    """Makes store objects that share one place: two of them act like two workers (or a restart)."""
    kind = request.param
    made: list[Any] = []
    unique = f"t{uuid.uuid4().hex[:10]}_"

    if kind == "postgres" and not POSTGRES:
        pytest.skip("set OQTEST_POSTGRES to run against PostgreSQL")

    if kind == "redis" and not REDIS:
        pytest.skip("set OQTEST_REDIS to run against Redis")

    shared_memory = InMemorySessionStore()

    def factory() -> Any:
        if kind == "memory":
            return shared_memory

        if kind == "sqlite":
            store: Any = SQLiteSessionStore(tmp_path / "sessions.db")
        elif kind == "postgres":
            store = oq.stores.PostgresSessionStore(POSTGRES, table_prefix=unique)
        else:
            store = oq.stores.RedisSessionStore(REDIS, prefix=f"{unique}:")

        made.append(store)

        return store

    yield factory

    for store in made:
        if kind in ("postgres", "redis"):
            await store.aclose()
        else:
            store.close()

    if kind == "postgres":
        import psycopg

        with psycopg.connect(POSTGRES or "", autocommit=True) as conn:
            conn.execute(f"DROP TABLE IF EXISTS {unique}session_messages, {unique}sessions")
    elif kind == "redis":
        from redis import Redis

        client = Redis.from_url(REDIS or "")
        keys = list(client.scan_iter(match=f"{unique}:*"))

        if keys:
            client.delete(*keys)

        client.close()


def turn(text: str) -> list[Any]:
    return [user(text), AIMessage(f"re: {text}")]


async def test_a_new_session_is_empty_at_version_zero(make_store: Factory) -> None:
    record = await make_store().load("nobody")

    assert record.messages == [] and record.version == 0


async def test_messages_come_back_exactly_with_tool_calls_and_metadata(make_store: Factory) -> None:
    store = make_store()
    call = ToolCall(id="c1", name="weather", arguments={"city": "Lagos", "days": 2})
    messages = [
        user("Weather in Lagos? 🌦"),
        AIMessage("", tool_calls=[call]),
        call.respond({"temp_c": 31, "rain": False}),
        AIMessage("31°C and dry."),
        SystemMessage("summary text", metadata={"orqestra": "summary", "covers": 2}),
    ]

    saved = await store.append("s", messages, expected_version=0)
    loaded = await make_store().load("s")  # another worker, or after a restart

    assert saved.version == loaded.version == 1
    assert [m.model_dump() for m in loaded.messages] == [m.model_dump() for m in messages]
    assert loaded.updated_at is not None


async def test_a_stale_write_is_refused_with_the_current_version(make_store: Factory) -> None:
    store = make_store()
    await store.append("s", turn("one"), expected_version=0)

    with pytest.raises(SessionConflictError) as caught:
        await store.append("s", turn("late"), expected_version=0)

    assert caught.value.actual == 1
    assert len((await store.load("s")).messages) == 2


async def test_many_workers_writing_one_session_never_lose_or_interleave_a_turn(make_store: Factory) -> None:
    workers = [make_store() for _ in range(4)]

    async def write(index: int) -> None:
        store = workers[index % len(workers)]
        record = await store.load("busy")
        await save_session(store, "busy", turn(f"t{index}"), expected_version=record.version, attempts=50)

    await asyncio.gather(*(write(index) for index in range(20)))
    record = await make_store().load("busy")
    texts = [m.text for m in record.messages]

    assert record.version == 20 and len(texts) == 40
    assert sorted(texts[0::2]) == sorted(f"t{i}" for i in range(20))
    assert all(answer == f"re: {question}" for question, answer in zip(texts[0::2], texts[1::2], strict=True))


async def test_clearing_forgets_one_session_only(make_store: Factory) -> None:
    store = make_store()
    await store.append("a", turn("one"), expected_version=0)
    await store.append("b", turn("two"), expected_version=0)

    await store.clear("a")

    assert (await store.load("a")).version == 0
    assert len((await store.load("b")).messages) == 2


async def test_an_agent_remembers_through_the_store_after_a_restart(make_store: Factory) -> None:
    fake = FakeProvider(["Hi Amaka!", "You are Amaka."])
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=FakeClock())

    await oq.Agent(llm, session_store=make_store()).arun("I am Amaka.", session="c42")
    await oq.Agent(llm, session_store=make_store()).arun("Who am I?", session="c42")  # a new process

    assert [m.text for m in fake.requests[1].messages] == ["I am Amaka.", "Hi Amaka!", "Who am I?"]


# ============================================================================
# THE NETWORK STORES ON THEIR OWN
# ============================================================================


@pytest.mark.skipif(not POSTGRES and not REDIS, reason="needs OQTEST_POSTGRES or OQTEST_REDIS")
async def test_session_ids_list_the_newest_first(make_store: Factory) -> None:
    store = make_store()

    if not hasattr(store, "session_ids") or isinstance(store, SQLiteSessionStore):
        pytest.skip("async session_ids is on the network stores")

    for name in ("old", "middle", "new"):
        await store.append(name, turn(name), expected_version=0)
        await asyncio.sleep(0.01)

    assert (await store.session_ids())[:3] == ["new", "middle", "old"]
    assert await store.session_ids(limit=1) == ["new"]


@pytest.mark.skipif(not REDIS, reason="set OQTEST_REDIS")
async def test_redis_forgets_a_quiet_conversation_after_its_ttl() -> None:
    prefix = f"t{uuid.uuid4().hex[:10]}:"
    store = oq.stores.RedisSessionStore(REDIS, prefix=prefix, ttl=1)

    try:
        await store.append("brief", turn("hello"), expected_version=0)
        assert (await store.load("brief")).version == 1

        await asyncio.sleep(2.2)

        assert (await store.load("brief")).version == 0
        assert "brief" not in await store.session_ids()
    finally:
        await store.aclose()


def test_a_database_that_cannot_be_reached_fails_clearly_without_the_password() -> None:
    pytest.importorskip("psycopg")
    store = oq.stores.PostgresSessionStore("postgresql://app:hunter2@127.0.0.1:1/app", connect_timeout=1)

    with pytest.raises(StorageConnectionError) as caught:
        asyncio.run(store.load("s"))

    assert "hunter2" not in str(caught.value) and "hunter2" not in repr(store)
    assert caught.value.backend == "postgres"


async def test_a_redis_that_cannot_be_reached_fails_clearly_without_the_password() -> None:
    pytest.importorskip("redis")
    store = oq.stores.RedisSessionStore("redis://:hunter2@127.0.0.1:1/0")

    try:
        with pytest.raises(StorageConnectionError) as caught:
            await store.load("s")
    finally:
        await store.aclose()

    assert "hunter2" not in str(caught.value) and "hunter2" not in repr(store)
    assert caught.value.backend == "redis"


def test_bad_settings_are_refused_before_anything_connects() -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("redis")

    with pytest.raises(oq.errors.ConfigurationError):
        oq.stores.PostgresSessionStore("postgresql://x", table_prefix="drop table;")

    with pytest.raises(oq.errors.ConfigurationError):
        oq.stores.PostgresSessionStore()

    with pytest.raises(oq.errors.ConfigurationError):
        oq.stores.RedisSessionStore("redis://x", ttl=0)
