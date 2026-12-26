"""Stores that do I/O are called off the event loop, so a slow disk never stalls other async work."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import orqestra as oq
from orqestra.core.context import Budget
from orqestra.stores import InMemoryBudgetStore, SQLiteBudgetStore, SQLiteIdempotencyStore
from orqestra.testing import FakeClock, FakeProvider

PRICE = oq.catalog.Price(input=1.0, output=10.0)


class Spy:
    """Wraps a store and records which thread each call ran on."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.threads: list[str] = []

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.inner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            self.threads.append(threading.current_thread().name)
            return method(*args, **kwargs)

        return call


def test_a_sqlite_budget_is_read_and_written_off_the_event_loop(tmp_path: Path) -> None:
    store = Spy(SQLiteBudgetStore(tmp_path / "b.db"))
    budget = Budget(max_cost_usd=1.0, name="t", store=store)
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": FakeProvider(["hi"], prices=PRICE)}, clock=FakeClock(), retry=oq.Retry(max_attempts=1))

    async def main() -> str:
        loop_thread = threading.current_thread().name
        await llm.achat("hello", max_tokens=10, context=oq.RunContext(budget=budget))
        return loop_thread

    loop_thread = asyncio.run(main())

    assert store.threads, "the store was never called"
    assert loop_thread not in store.threads
    assert budget.cost_usd > 0 and budget.llm_calls == 1


def test_an_in_memory_budget_stays_on_the_loop() -> None:
    threads: list[str] = []

    class Recording(InMemoryBudgetStore):
        def reserve(self, *args: Any, **kwargs: Any) -> Any:
            threads.append(threading.current_thread().name)
            return super().reserve(*args, **kwargs)

        def commit(self, *args: Any, **kwargs: Any) -> Any:
            threads.append(threading.current_thread().name)
            return super().commit(*args, **kwargs)

    budget = Budget(max_cost_usd=1.0, name="t", store=Recording())

    async def main() -> str:
        ctx = oq.RunContext(budget=budget)
        hold = await ctx.areserve(cost_usd=0.1, input_tokens=1, output_tokens=1)
        assert hold is not None
        await ctx.arecord_usage(oq.Usage(input_tokens=1, output_tokens=1, cost_usd=0.01), hold=hold)
        return threading.current_thread().name

    loop_thread = asyncio.run(main())

    assert set(threads) == {loop_thread}  # no thread hop for a store that does no I/O
    assert abs(budget.cost_usd - 0.01) < 1e-12


def test_a_sqlite_idempotency_store_is_called_off_the_event_loop(tmp_path: Path) -> None:
    store = Spy(SQLiteIdempotencyStore(tmp_path / "i.db"))

    @oq.tool(side_effects=True)
    def charge(amount: int) -> str:
        """Charge a card."""
        return f"charged {amount}"

    call = oq.ToolCall(id="c1", name="charge", arguments={"amount": 5})

    async def main() -> str:
        await oq.tools.ToolExecutor([charge], idempotency=store).execute_many([call], oq.RunContext())
        return threading.current_thread().name

    loop_thread = asyncio.run(main())

    assert store.threads and loop_thread not in store.threads


# ============================================================================
# RISKY DEFAULTS
# ============================================================================


def test_a_side_effect_on_the_default_store_warns_once(caplog: Any, monkeypatch: Any) -> None:
    from orqestra.tools import executor

    monkeypatch.setattr(executor, "_warned_in_memory", False)

    @oq.tool(side_effects=True)
    def charge(amount: int) -> str:
        """Charge a card."""
        return "ok"

    calls = [oq.ToolCall(id=f"c{i}", name="charge", arguments={"amount": i}) for i in range(3)]

    with caplog.at_level("WARNING", logger="orqestra.tools"):
        asyncio.run(oq.tools.ToolExecutor([charge]).execute_many(calls, oq.RunContext()))

    warnings = [r for r in caplog.records if "kept in memory only" in r.getMessage()]
    assert len(warnings) == 1 and "SQLiteIdempotencyStore" in warnings[0].getMessage()


def test_choosing_the_in_memory_store_yourself_is_quiet(caplog: Any, monkeypatch: Any) -> None:
    from orqestra.stores import InMemoryIdempotencyStore
    from orqestra.tools import executor

    monkeypatch.setattr(executor, "_warned_in_memory", False)

    @oq.tool(side_effects=True)
    def charge(amount: int) -> str:
        """Charge a card."""
        return "ok"

    with caplog.at_level("WARNING", logger="orqestra.tools"):
        asyncio.run(
            oq.tools.ToolExecutor([charge], idempotency=InMemoryIdempotencyStore()).execute_many(
                [oq.ToolCall(id="c", name="charge", arguments={"amount": 1})], oq.RunContext()
            )
        )

    assert not [r for r in caplog.records if "kept in memory only" in r.getMessage()]


def test_traces_keep_content_only_in_development_and_on_this_machine() -> None:
    from orqestra.observability.exporters.otlp import OTLPExporter
    from orqestra.observability.tracer import Tracer

    local = OTLPExporter("http://localhost:4318/v1/traces")
    remote = OTLPExporter("https://otel.example.com/v1/traces")

    assert Tracer([]).capture == "full"
    assert Tracer([], environment="dev").capture == "full"
    assert Tracer([local]).capture == "full"
    assert Tracer([], environment="production").capture == "metadata"
    assert Tracer([remote]).capture == "metadata"
    assert Tracer([remote], capture="full").capture == "full"  # asked for: kept
    assert Tracer([], environment="production", capture="full").capture == "full"


def test_worker_threads_do_not_leak_sqlite_connections(tmp_path: Path) -> None:
    store = SQLiteBudgetStore(tmp_path / "b.db")
    budget = Budget(max_cost_usd=100.0, name="t", store=store)

    async def one_call() -> None:
        ctx = oq.RunContext(budget=budget)
        hold = await ctx.areserve(cost_usd=0.01, input_tokens=1, output_tokens=1)
        await ctx.arecord_usage(oq.Usage(input_tokens=1, output_tokens=1, cost_usd=0.01), hold=hold)

    for _ in range(60):  # every asyncio.run has its own worker threads, which end with it
        asyncio.run(one_call())

    open_connections = len(store._db._connections)
    assert open_connections <= 3, f"{open_connections} connections still open: one per ended thread leaks files"
    assert abs(budget.cost_usd - 0.6) < 1e-9
