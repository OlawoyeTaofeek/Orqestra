"""Tests for orqestra.core.context."""

from __future__ import annotations

import asyncio
import threading

import pytest

from orqestra.core.context import (
    Budget,
    CancellationToken,
    FakeClock,
    RunContext,
    SystemClock,
    ToolCallContext,
    current_run_context,
    emit_event,
    require_run_context,
)
from orqestra.core.errors import (
    AgentTimeoutError,
    BudgetExceededError,
    OperationCancelledError,
    RunStateError,
)
from orqestra.core.events import BudgetWarning, CustomEvent, EventBus
from orqestra.core.messages import ToolCall
from orqestra.core.protocols import Clock, ToolContext
from orqestra.core.usage import Usage


class TestClocks:
    def test_protocol(self) -> None:
        assert isinstance(SystemClock(), Clock) and isinstance(FakeClock(), Clock)

    def test_system_clock(self) -> None:
        clock = SystemClock()
        assert clock.now().tzinfo is not None
        assert clock.monotonic() <= clock.monotonic()

    @pytest.mark.asyncio
    async def test_fake_clock_sleep_is_instant_and_recorded(self) -> None:
        clock = FakeClock()
        start = clock.now()
        await clock.sleep(30)
        await clock.sleep(-5)  # clamps to 0
        assert clock.sleeps == [30.0, 0.0] and clock.monotonic() == 30.0
        assert (clock.now() - start).total_seconds() == 30

    def test_fake_clock_cannot_go_back(self) -> None:
        with pytest.raises(ValueError):
            FakeClock().advance(-1)


class TestCancellation:
    def test_cancel_and_reason(self) -> None:
        token = CancellationToken()
        token.raise_if_cancelled()
        token.cancel("user stopped")
        token.cancel("later")  # first reason wins
        assert token.cancelled and token.reason == "user stopped"
        with pytest.raises(OperationCancelledError, match="user stopped"):
            token.raise_if_cancelled()

    def test_children_follow_parent_not_reverse(self) -> None:
        parent = CancellationToken()
        child = parent.child()
        child.cancel()
        assert not parent.cancelled
        other = parent.child()
        parent.cancel("stop")
        assert other.cancelled and other.reason == "stop"

    def test_child_of_cancelled_parent_starts_cancelled(self) -> None:
        parent = CancellationToken()
        parent.cancel("x")
        assert parent.child().cancelled

    def test_callbacks(self) -> None:
        token = CancellationToken()
        calls: list[int] = []
        token.on_cancel(lambda: calls.append(1))
        def broken() -> None:
            raise ZeroDivisionError

        token.on_cancel(broken)  # a broken callback does not stop the others
        token.on_cancel(lambda: calls.append(2))
        token.cancel()
        token.on_cancel(lambda: calls.append(3))  # already cancelled: immediate
        assert calls == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_wait_wakes_from_another_thread(self) -> None:
        token = CancellationToken()
        threading.Timer(0.01, token.cancel).start()
        await asyncio.wait_for(token.wait(), timeout=2)
        assert token.cancelled
        await token.wait()  # already cancelled: returns


class TestBudget:
    def test_validation(self) -> None:
        with pytest.raises(ValueError):
            Budget(max_cost_usd=-1)
        with pytest.raises(ValueError):
            Budget(warn_at=0)

    def test_unlimited_never_exceeds(self) -> None:
        budget = Budget()
        budget.record_usage(Usage(input_tokens=10**9, cost_usd=1e6))
        budget.check()

    def test_call_limit_allows_exactly_n(self) -> None:
        budget = Budget(max_llm_calls=2)
        budget.record_usage(Usage())
        budget.check()
        budget.record_usage(Usage())
        with pytest.raises(BudgetExceededError) as info:
            budget.check()
        assert info.value.budget == "llm_calls" and info.value.limit == 2 and info.value.used == 2

    def test_cost_and_tokens(self) -> None:
        budget = Budget(max_cost_usd=1.0, max_total_tokens=100)
        budget.record_usage(Usage(input_tokens=60, output_tokens=30, cost_usd=0.4))
        budget.check()
        assert budget.remaining_cost_usd == pytest.approx(0.6)
        budget.record_usage(Usage(input_tokens=5, output_tokens=5, cost_usd=0.1))
        with pytest.raises(BudgetExceededError, match="total_tokens"):
            budget.check()

    def test_unpriced_calls_counted(self) -> None:
        budget = Budget(max_cost_usd=1.0)
        budget.record_usage(Usage(input_tokens=5))
        assert budget.unpriced_calls == 1 and budget.cost_usd == 0

    def test_tool_call_limit(self) -> None:
        budget = Budget(max_tool_calls=1)
        budget.record_tool_call()
        with pytest.raises(BudgetExceededError, match="tool_calls"):
            budget.check()

    def test_parent_budget_enforced_and_recorded(self) -> None:
        tenant = Budget(max_cost_usd=1.0, name="tenant")
        run = Budget(max_cost_usd=10.0, parent=tenant)
        run.record_usage(Usage(cost_usd=1.0))
        assert tenant.cost_usd == 1.0
        with pytest.raises(BudgetExceededError):
            run.check()

    def test_warning_once(self) -> None:
        budget = Budget(max_cost_usd=1.0, warn_at=0.5)
        assert budget.consume_warning() is None
        budget.record_usage(Usage(cost_usd=0.6))
        warning = budget.consume_warning()
        assert isinstance(warning, BudgetWarning) and warning.spent_usd == pytest.approx(0.6)
        assert budget.consume_warning() is None

    def test_snapshot_and_repr(self) -> None:
        budget = Budget(max_cost_usd=2.0, name="acme")
        assert budget.snapshot()["limits"] == {"cost_usd": 2.0}
        assert "acme" in repr(budget)

    def test_thread_safety(self) -> None:
        budget = Budget()
        threads = [threading.Thread(target=lambda: [budget.record_usage(Usage(input_tokens=1)) for _ in range(500)]) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert budget.input_tokens == 4000 and budget.llm_calls == 4000


class TestRunContext:
    def test_ids_generated(self) -> None:
        ctx = RunContext()
        assert ctx.run_id.startswith("run_") and len(ctx.trace_id) == 32 and len(ctx.span_id) == 16
        assert ctx.step == 0 and ctx.step_id is None

    def test_emit_stamps_context(self) -> None:
        bus = EventBus()
        log = bus.record()
        ctx = RunContext(agent="bot", session_id="sess_1", bus=bus, attributes={"tenant": "acme"})
        step_id = ctx.begin_step()
        ctx.emit(CustomEvent(name="x"))
        event = log[0]
        assert (event.run_id, event.trace_id, event.span_id) == (ctx.run_id, ctx.trace_id, ctx.span_id)
        assert event.step_id == step_id and event.agent == "bot" and event.session_id == "sess_1"
        assert event.attributes == {"tenant": "acme"} and event.sequence == 0

    def test_child_span_links_to_parent_and_shares_state(self) -> None:
        bus = EventBus()
        log = bus.record()
        ctx = RunContext(bus=bus, budget=Budget(max_llm_calls=10))
        child = ctx.child()
        assert child.parent_span_id == ctx.span_id and child.span_id != ctx.span_id
        assert child.run_id == ctx.run_id and child.trace_id == ctx.trace_id
        child.begin_step()
        assert ctx.step == 1  # shared counter
        child.record_usage(Usage(input_tokens=3, output_tokens=2))
        assert ctx.usage.total_tokens == 5 and ctx.budget is child.budget
        child.emit(CustomEvent(name="c"))
        assert log[0].parent_span_id == ctx.span_id
        sequences = [ctx.emit(CustomEvent(name="a")).sequence, child.emit(CustomEvent(name="b")).sequence]
        assert sequences == [1, 2]  # one ordered stream for the run

    def test_span_activates_ambient_context(self) -> None:
        ctx = RunContext()
        assert current_run_context() is None
        with ctx.span() as span:
            assert current_run_context() is span
        assert current_run_context() is None

    @pytest.mark.asyncio
    async def test_ambient_context_reaches_tasks(self) -> None:
        ctx = RunContext()

        async def worker() -> str | None:
            found = current_run_context()
            return found.run_id if found else None

        with ctx.activate():
            assert await asyncio.create_task(worker()) == ctx.run_id
        assert await asyncio.create_task(worker()) is None

    def test_require_and_emit_event(self) -> None:
        with pytest.raises(RunStateError):
            require_run_context()

        event = CustomEvent(name="free")
        assert emit_event(event) is event  # silent without a context

        bus = EventBus()
        log = bus.record()
        ctx = RunContext(bus=bus)
        with ctx.activate():
            assert require_run_context() is ctx
            emit_event(CustomEvent(name="traced"))
        assert log[0].run_id == ctx.run_id

    def test_check_cancel_deadline_budget(self) -> None:
        clock = FakeClock()
        ctx = RunContext(clock=clock, timeout=10, budget=Budget(max_llm_calls=1))
        ctx.check()
        assert ctx.remaining_seconds() == 10
        clock.advance(4)
        assert ctx.remaining_seconds() == 6 and ctx.elapsed == 4
        ctx.record_usage(Usage())
        with pytest.raises(BudgetExceededError):
            ctx.check()
        clock.advance(7)
        assert ctx.expired
        with pytest.raises(AgentTimeoutError):
            ctx.check()
        ctx.cancel.cancel("stop")
        with pytest.raises(OperationCancelledError):  # cancellation is checked first
            ctx.check()

    def test_no_deadline(self) -> None:
        ctx = RunContext()
        assert ctx.remaining_seconds() is None and not ctx.expired

    def test_bad_timeout(self) -> None:
        with pytest.raises(ValueError):
            RunContext(timeout=0)

    def test_budget_warning_emitted_through_context(self) -> None:
        bus = EventBus()
        log = bus.record("budget.*")
        ctx = RunContext(bus=bus, budget=Budget(max_cost_usd=1.0, warn_at=0.5))
        ctx.record_usage(Usage(cost_usd=0.4))
        ctx.record_usage(Usage(cost_usd=0.2))
        ctx.record_usage(Usage(cost_usd=0.1))
        assert log.types() == ["budget.warning"]
        assert log[0].run_id == ctx.run_id

    def test_describe(self) -> None:
        info = RunContext(agent="a", budget=Budget(max_cost_usd=1)).describe()
        assert info["agent"] == "a" and info["budget"]["limits"] == {"cost_usd": 1}


class TestToolCallContext:
    def _call(self, **args: object) -> ToolCall:
        return ToolCall(id="call_1", name="send_sms", arguments=dict(args))

    def test_satisfies_protocol(self) -> None:
        tool_ctx = RunContext().tool_context(self._call(to="+234"))
        assert isinstance(tool_ctx, ToolContext) and isinstance(tool_ctx, ToolCallContext)
        assert tool_ctx.call_id == "call_1" and tool_ctx.tool_name == "send_sms" and tool_ctx.attempt == 1

    def test_idempotency_key_stable_across_retries_and_processes(self) -> None:
        ctx = RunContext(run_id="run_fixed")
        ctx.begin_step()
        first = ctx.tool_context(self._call(to="+234"), attempt=1)
        retry = ctx.tool_context(self._call(to="+234"), attempt=2)
        assert first.idempotency_key == retry.idempotency_key and retry.attempt == 2
        rebuilt = RunContext(run_id="run_fixed")
        rebuilt.begin_step()
        assert rebuilt.tool_context(self._call(to="+234")).idempotency_key == first.idempotency_key

    def test_key_differs_by_step_args_and_occurrence(self) -> None:
        ctx = RunContext(run_id="run_fixed")
        ctx.begin_step()
        a = ctx.tool_context(self._call(to="+1")).idempotency_key
        assert a != ctx.tool_context(self._call(to="+2")).idempotency_key
        assert a != ctx.tool_context(self._call(to="+1"), occurrence=1).idempotency_key
        ctx.begin_step()
        assert a != ctx.tool_context(self._call(to="+1")).idempotency_key

    def test_emit_and_check(self) -> None:
        bus = EventBus()
        log = bus.record()
        ctx = RunContext(bus=bus)
        tool_ctx = ctx.tool_context(self._call())
        tool_ctx.emit(CustomEvent(name="progress"))
        assert log[0].run_id == ctx.run_id
        tool_ctx.check()
        ctx.cancel.cancel()
        with pytest.raises(OperationCancelledError):
            tool_ctx.check()

    def test_counts_tool_call_in_budget(self) -> None:
        budget = Budget(max_tool_calls=5)
        RunContext(budget=budget).tool_context(self._call())
        assert budget.tool_calls == 1