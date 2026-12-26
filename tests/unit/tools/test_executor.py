# tests/unit/tools/test_executor.py
"""Tests for orqestra.tools.executor."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

import httpx2
import pytest

import orqestra as oq
from orqestra.core.blocks import ToolCall
from orqestra.core.context import Budget, FakeClock, RunContext
from orqestra.core.errors import (
    AgentTimeoutError,
    ApprovalExpiredError,
    BudgetExceededError,
    OperationCancelledError,
    RateLimitError,
    ToolArgumentsError,
    ToolExecutionError,
    ToolFatalError,
    ToolOutcomeUnknownError,
    ToolTimeoutError,
)
from orqestra.core.events import ApprovalRequested, EventBus
from orqestra.core.hooks import HookManager, HookResult
from orqestra.core.protocols import ApprovalDecision, ToolContext
from orqestra.tools import (
    ArgumentGuard,
    CallLimit,
    DenyTools,
    ToolExecutor,
    tool,
)

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def make_ctx(**kw: Any) -> tuple[RunContext, Any]:
    bus = EventBus()
    log = bus.record()
    kw.setdefault("clock", FakeClock())

    return RunContext(bus=bus, **kw), log


def call(tool_name: str, /, **arguments: Any) -> ToolCall:
    return ToolCall(name=tool_name, arguments=arguments)


# --------------------------------------------------------------------- tools
@tool
def add(a: int, b: int) -> int:
    """Add."""
    return a + b


@tool
def big() -> str:
    """Large output."""
    return "x" * 500


@tool(max_result_chars=20)
def capped() -> str:
    """Capped output."""
    return "y" * 500


@tool
def broken() -> str:
    """Raises."""
    raise ValueError("kaput")


@tool
def fatal() -> str:
    """Fatal."""
    raise ToolFatalError("stop everything")


class Flaky:
    """Fails with a retryable error N times, then succeeds."""

    def __init__(self, failures: int, **policy: Any) -> None:
        self.failures = failures
        self.calls = 0
        self.keys: list[str] = []

        @tool(retries=3, **policy)
        def flaky(ctx: ToolContext) -> str:
            """Flaky."""
            self.calls += 1
            self.keys.append(ctx.idempotency_key)

            if self.calls <= self.failures:
                raise ToolTimeoutError("slow", tool_name="flaky")

            return f"ok after {self.calls}"

        self.tool = flaky


class Approver:
    def __init__(self, decision: ApprovalDecision | None = None, *, expire: bool = False) -> None:
        self.decision = decision or ApprovalDecision(decision="approved", decided_by="ada")
        self.expire = expire
        self.requests: list[ApprovalRequested] = []

    async def request(self, approval: ApprovalRequested) -> ApprovalDecision:
        self.requests.append(approval)

        if self.expire:
            raise ApprovalExpiredError("too late")

        return self.decision


# ----------------------------------------------------------------- basics
def test_runs_a_tool_and_emits_events() -> None:
    ctx, log = make_ctx()
    out = run(ToolExecutor([add]).execute(call("add", a=1, b=2), ctx))

    assert out.result.content == "3" and not out.is_error
    assert out.attempts == 1 and out.message.tool_call_id == out.call.id and out.message.name == "add"
    assert log.types() == ["tool.requested", "tool.started", "tool.completed"]


def test_accepts_toolbox_registry_and_functions() -> None:
    def plain(x: int) -> int:
        """Plain."""
        return x * 2

    for source in (oq.tools.Toolbox(add), [add], [plain]):
        name = "plain" if source == [plain] else "add"
        args = {"x": 2} if name == "plain" else {"a": 1, "b": 1}
        assert not run(ToolExecutor(source).execute(call(name, **args))).is_error


def test_unknown_tool_suggests_names() -> None:
    ctx, log = make_ctx()
    out = run(ToolExecutor([add]).execute(call("ad", a=1), ctx))

    assert out.is_error and "Did you mean 'add'" in str(out.result.content)
    assert out.result.metadata["error"] == "tool_not_found"
    assert log.types() == ["tool.requested", "tool.completed"]
    assert "Available tools" in str(run(ToolExecutor([add]).execute(call("zzzzzz"))).result.content)


def test_unparseable_arguments_are_reported_to_the_model() -> None:
    bad = ToolCall.from_arguments("add", "{not json")
    out = run(ToolExecutor([add]).execute(bad))

    assert out.is_error and "valid JSON" in str(out.result.content) and out.attempts == 0


def test_invalid_arguments_become_error_result() -> None:
    out = run(ToolExecutor([add]).execute(call("add", a="x", b=1)))

    assert out.is_error and out.result.metadata["error"] == "tool_arguments_invalid"


def test_unexpected_exception_is_wrapped_not_raised() -> None:
    out = run(ToolExecutor([broken]).execute(call("broken")))

    assert out.is_error and "kaput" in str(out.result.content)
    assert isinstance(out.error, ToolExecutionError)


def test_fatal_error_propagates_and_is_reported() -> None:
    ctx, log = make_ctx()

    with pytest.raises(ToolFatalError):
        run(ToolExecutor([fatal]).execute(call("fatal"), ctx))

    assert "tool.failed" in log.types()


def test_result_truncation_default_and_per_tool() -> None:
    out = run(ToolExecutor([big, capped], default_max_result_chars=100).execute(call("big")))
    assert len(str(out.result.content)) < 200

    small = run(ToolExecutor([capped]).execute(call("capped")))
    assert len(str(small.result.content)) < 120


# ----------------------------------------------------------------- retries
def test_retries_retryable_errors_with_backoff_and_same_key() -> None:
    f = Flaky(2)
    ctx, log = make_ctx()
    out = run(ToolExecutor([f.tool]).execute(call("flaky"), ctx))
    clock = ctx.clock

    assert out.result.content == "ok after 3" and out.attempts == 3
    assert isinstance(clock, FakeClock) and clock.sleeps == [0.5, 1.0]
    assert len(set(f.keys)) == 1  # same idempotency key on every attempt
    assert log.types().count("tool.started") == 3 and log.types().count("tool.failed") == 2


def test_gives_up_after_retries_and_reports_error() -> None:
    f = Flaky(10)
    out = run(ToolExecutor([f.tool]).execute(call("flaky")))

    assert out.is_error and out.attempts == 4 and f.calls == 4


def test_side_effect_tool_is_not_retried_for_plain_retryable_error() -> None:
    @tool(retries=3, side_effects=True)
    def charge() -> str:
        """Charge."""
        raise ToolExecutionError("declined", tool_name="charge")

    out = run(ToolExecutor([charge]).execute(call("charge")))

    assert out.is_error and out.attempts == 1


def test_idempotent_side_effect_tool_is_retried() -> None:
    f = Flaky(1, side_effects=True, idempotent=True)

    assert run(ToolExecutor([f.tool]).execute(call("flaky"))).attempts == 2


def test_side_effect_timeout_means_outcome_unknown() -> None:
    @tool(side_effects=True, timeout=0.05)
    async def pay() -> str:
        """Pay."""
        await asyncio.sleep(5)
        return "done"

    with pytest.raises(ToolOutcomeUnknownError):
        run(ToolExecutor([pay]).execute(call("pay")))


def test_timeout_of_safe_tool_is_error_result() -> None:
    @tool(timeout=0.05)
    async def slow() -> str:
        """Slow."""
        await asyncio.sleep(5)
        return "done"

    out = run(ToolExecutor([slow]).execute(call("slow")))

    assert out.is_error and out.result.metadata["error"] == "tool_timeout"


def test_default_timeout_applies_to_tools_without_one() -> None:
    class Slow:
        spec = add.spec

        async def invoke(self, arguments: Any, context: ToolContext | None = None) -> Any:
            await asyncio.sleep(5)

    out = run(ToolExecutor([Slow()], default_timeout=0.05).execute(call("add", a=1, b=1)))

    assert out.is_error and "timed out" in str(out.result.content)


# ------------------------------------------------------------ run control
def test_cancellation_stops_a_running_tool() -> None:
    @tool(timeout=10)
    async def waiter() -> str:
        """Wait."""
        await asyncio.sleep(5)
        return "x"

    ctx, _ = make_ctx()

    async def go() -> None:
        task = asyncio.ensure_future(ToolExecutor([waiter]).execute(call("waiter"), ctx))
        await asyncio.sleep(0.05)
        ctx.cancel.cancel("stop")
        await task

    with pytest.raises(OperationCancelledError):
        run(go())


def test_cancelled_run_does_not_start_tool() -> None:
    ctx, _ = make_ctx()
    ctx.cancel.cancel()

    with pytest.raises(OperationCancelledError):
        run(ToolExecutor([add]).execute(call("add", a=1, b=1), ctx))


def test_deadline_and_budget_propagate() -> None:
    ctx, _ = make_ctx(timeout=5)
    assert isinstance(ctx.clock, FakeClock)
    ctx.clock.advance(10)

    with pytest.raises(AgentTimeoutError):
        run(ToolExecutor([add]).execute(call("add", a=1, b=1), ctx))

    ctx2, _ = make_ctx(budget=Budget(max_tool_calls=1))
    ex = ToolExecutor([add])
    run(ex.execute(call("add", a=1, b=1), ctx2))

    with pytest.raises(BudgetExceededError):
        run(ex.execute(call("add", a=2, b=2), ctx2))


# ------------------------------------------------------------------- hooks
def test_before_hook_changes_arguments() -> None:
    hooks = HookManager()
    hooks.before_tool(lambda p: HookResult.replace({"a": 10, "b": 10}))

    assert run(ToolExecutor([add], hooks=hooks).execute(call("add", a=1, b=1))).result.content == "20"


def test_before_hook_short_circuit_skips_tool() -> None:
    hooks = HookManager()
    hooks.before_tool(lambda p: HookResult.short_circuit("cached!"))
    ctx, log = make_ctx()
    out = run(ToolExecutor([broken], hooks=hooks).execute(call("broken"), ctx))

    assert out.result.content == "cached!" and out.cached and out.attempts == 0
    assert "tool.started" not in log.types()


def test_after_hook_rewrites_result() -> None:
    hooks = HookManager()
    hooks.after_tool(lambda p: HookResult.replace("clean"))

    assert run(ToolExecutor([add], hooks=hooks).execute(call("add", a=1, b=1))).result.content == "clean"


def test_error_hook_can_recover() -> None:
    hooks = HookManager()
    hooks.on_tool_error(lambda p: HookResult.recover("fallback"))
    out = run(ToolExecutor([broken], hooks=hooks).execute(call("broken")))

    assert out.result.content == "fallback" and not out.is_error


# ------------------------------------------------------- guards & approval
def test_guard_denial_is_error_result_with_event() -> None:
    ctx, log = make_ctx()
    out = run(ToolExecutor([add], guards=[DenyTools(["add"])]).execute(call("add", a=1, b=1), ctx))

    assert out.is_error and out.result.metadata["error"] == "tool_permission_denied" and out.attempts == 0
    assert "guardrail.triggered" in log.types()


def test_guards_see_final_arguments_after_hooks() -> None:
    hooks = HookManager()
    hooks.before_tool(lambda p: HookResult.replace({"a": 999, "b": 1}))
    guard = ArgumentGuard("add", when=lambda a: a["a"] > 100)

    assert run(ToolExecutor([add], hooks=hooks, guards=[guard]).execute(call("add", a=1, b=1))).is_error


def test_call_limit_guard_across_one_run() -> None:
    ctx, _ = make_ctx()
    ex = ToolExecutor([add], guards=[CallLimit(1)])
    first = run(ex.execute(call("add", a=1, b=1), ctx))
    second = run(ex.execute(call("add", a=1, b=2), ctx))

    assert not first.is_error and second.is_error


@tool(needs_approval=True, side_effects=True)
def wire(amount: int) -> str:
    """Wire money."""
    return f"sent {amount}"


def test_approval_required_and_granted() -> None:
    approver = Approver()
    ctx, log = make_ctx()
    out = run(ToolExecutor([wire], approvals=approver).execute(call("wire", amount=5), ctx))

    assert out.result.content == "sent 5" and out.approval is not None
    assert approver.requests[0].tool_name == "wire"
    assert log.types()[:4] == ["tool.requested", "approval.requested", "approval.resolved", "tool.started"]


def test_approval_rejected_never_runs_tool() -> None:
    approver = Approver(ApprovalDecision(decision="rejected", reason="too risky"))
    out = run(ToolExecutor([wire], approvals=approver).execute(call("wire", amount=5)))

    assert out.is_error and "too risky" in str(out.result.content) and out.attempts == 0


def test_approval_modified_arguments_are_used() -> None:
    approver = Approver(ApprovalDecision(decision="modified", arguments={"amount": 1}))
    out = run(ToolExecutor([wire], approvals=approver).execute(call("wire", amount=5000)))

    assert out.result.content == "sent 1" and out.call.arguments == {"amount": 1}


def test_a_call_that_cannot_run_is_sent_back_to_the_model_without_asking_anyone() -> None:
    approver = Approver()
    out = run(ToolExecutor([wire], approvals=approver).execute(call("wire", amount="a lot")))

    assert out.is_error and isinstance(out.error, ToolArgumentsError) and "amount" in str(out.result.content)
    assert approver.requests == [] and out.attempts == 0  # nobody was asked to approve a call that would fail


def test_a_change_made_by_the_approver_is_checked_too() -> None:
    approver = Approver(ApprovalDecision(decision="modified", arguments={"amount": "five"}))
    out = run(ToolExecutor([wire], approvals=approver).execute(call("wire", amount=5)))

    assert out.is_error and isinstance(out.error, ToolArgumentsError) and out.attempts == 0


def test_approval_without_handler_fails_closed() -> None:
    out = run(ToolExecutor([wire]).execute(call("wire", amount=5)))

    assert out.is_error and "none is available" in str(out.result.content) and out.attempts == 0


def test_approval_expiry_is_denial() -> None:
    ctx, log = make_ctx()
    out = run(ToolExecutor([wire], approvals=Approver(expire=True)).execute(call("wire", amount=5), ctx))

    assert out.is_error and "expired" in str(out.result.content)
    assert "approval.resolved" in log.types()


def test_conditional_approval_rule() -> None:
    @tool(needs_approval=lambda a: a["amount"] > 100)
    def refund(amount: int) -> str:
        """Refund."""
        return "ok"

    approver = Approver()
    ex = ToolExecutor([refund], approvals=approver)
    run(ex.execute(call("refund", amount=5)))
    run(ex.execute(call("refund", amount=500)))

    assert len(approver.requests) == 1


def test_guard_ask_forces_approval() -> None:
    approver = Approver()
    guard = ArgumentGuard("add", when=lambda a: True, action="ask", reason="please check")
    run(ToolExecutor([add], guards=[guard], approvals=approver).execute(call("add", a=1, b=1)))

    assert approver.requests[0].reason == "please check"


# -------------------------------------------------------------- many calls
def test_execute_many_preserves_order_and_runs_in_parallel() -> None:
    @tool
    async def nap(ms: int) -> int:
        """Nap."""
        await asyncio.sleep(ms / 1000)
        return ms

    calls = [call("nap", ms=150), call("nap", ms=100), call("nap", ms=50)]
    results = run(ToolExecutor([nap]).execute_many(calls))

    assert [r.result.content for r in results] == ["150", "100", "50"]


def test_parallel_calls_overlap_in_time() -> None:
    order: list[str] = []

    @tool
    async def step(name: str) -> str:
        """Step."""
        order.append(f"start {name}")
        await asyncio.sleep(0.05)
        order.append(f"end {name}")
        return name

    run(ToolExecutor([step]).execute_many([call("step", name="a"), call("step", name="b")]))

    assert order[:2] == ["start a", "start b"]


def test_non_parallel_safe_tool_runs_alone_in_order() -> None:
    order: list[str] = []

    @tool(parallel_safe=False)
    async def serial(name: str) -> str:
        """Serial."""
        order.append(f"start {name}")
        await asyncio.sleep(0.02)
        order.append(f"end {name}")
        return name

    run(ToolExecutor([serial]).execute_many([call("serial", name="a"), call("serial", name="b")]))

    assert order == ["start a", "end a", "start b", "end b"]


def test_identical_parallel_calls_get_distinct_idempotency_keys() -> None:
    keys: list[str] = []

    @tool
    def grab(ctx: ToolContext) -> str:
        """Grab."""
        keys.append(ctx.idempotency_key)
        return "x"

    run(ToolExecutor([grab]).execute_many([call("grab"), call("grab")]))

    assert len(set(keys)) == 2


def test_max_parallel_limits_concurrency() -> None:
    running = 0
    peak = 0

    @tool
    async def hold() -> str:
        """Hold."""
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.03)
        running -= 1
        return "x"

    run(ToolExecutor([hold], max_parallel=2).execute_many([call("hold") for _ in range(6)]))

    assert peak == 2


def test_fatal_error_in_batch_cancels_siblings() -> None:
    finished: list[str] = []

    @tool
    async def long() -> str:
        """Long."""
        await asyncio.sleep(0.5)
        finished.append("long")
        return "x"

    with pytest.raises(ToolFatalError):
        run(ToolExecutor([long, fatal]).execute_many([call("long"), call("fatal")]))

    assert finished == []


def test_validation_of_constructor_arguments() -> None:
    with pytest.raises(ValueError):
        ToolExecutor([add], max_parallel=0)

    with pytest.raises(ValueError):
        ToolExecutor([add], default_timeout=0)

    with pytest.raises(ValueError):
        ToolExecutor([add], backoff=0.5)


def test_works_without_a_run_context() -> None:
    assert run(ToolExecutor([add]).execute(call("add", a=2, b=2))).result.content == "4"
    assert [s.name for s in ToolExecutor([add]).specs()] == ["add"]


# ---------------------------------------------- failures raised by real libraries
def _http_error(status: int) -> httpx2.HTTPStatusError:
    request = httpx2.Request("GET", "https://api.example.com")

    return httpx2.HTTPStatusError(f"HTTP {status}", request=request, response=httpx2.Response(status, request=request))


def _raising(error: Exception, **policy: Any) -> tuple[Any, list[int]]:
    runs: list[int] = []

    @tool(retries=2, retry_delay=0, **policy)
    def work() -> str:
        """Work."""
        runs.append(1)
        raise error

    return work, runs


@pytest.mark.parametrize(
    ("error", "expected_runs"),
    [
        (ConnectionError("reset"), 3),
        (httpx2.ConnectError("no route"), 3),
        (httpx2.ReadTimeout("slow"), 3),
        (_http_error(503), 3),
        (_http_error(429), 3),
        (RateLimitError("busy"), 3),
        (ToolExecutionError("try me again", retryable=True), 3),
        (_http_error(404), 1),
        (ToolExecutionError("declined"), 1),
        (ValueError("a bug"), 1),
        (KeyError("a bug"), 1),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else str(value),
)
def test_retries_cover_the_errors_real_libraries_raise(error: Exception, expected_runs: int) -> None:
    work, runs = _raising(error)
    out = run(ToolExecutor([work]).execute(call("work")))

    assert out.is_error and len(runs) == expected_runs


@pytest.mark.parametrize("error", [httpx2.ReadTimeout("no reply"), _http_error(504), TimeoutError()])
def test_library_timeout_in_a_side_effect_tool_means_outcome_unknown(error: Exception) -> None:
    work, runs = _raising(error, side_effects=True)

    with pytest.raises(ToolOutcomeUnknownError):
        run(ToolExecutor([work]).execute(call("work")))

    assert len(runs) == 1


@pytest.mark.parametrize(
    "error",
    [ConnectionRefusedError(), httpx2.ConnectError("no route"), _http_error(402), _http_error(400), ToolExecutionError("declined")],
    ids=lambda value: type(value).__name__,
)
def test_a_side_effect_tool_that_certainly_did_not_act_reports_the_failure_once(error: Exception) -> None:
    work, runs = _raising(error, side_effects=True)
    out = run(ToolExecutor([work]).execute(call("work")))

    assert out.is_error and len(runs) == 1


@pytest.mark.parametrize(
    "error",
    [ConnectionError("reset"), ConnectionResetError(), httpx2.ReadError("dropped"), httpx2.RemoteProtocolError("closed"), _http_error(500), KeyError("a bug")],
    ids=lambda value: type(value).__name__,
)
def test_a_dropped_connection_or_crash_in_a_side_effect_tool_means_outcome_unknown(error: Exception) -> None:
    """The model must never hear "failed" when the payment may have gone through: it would pay again."""
    work, runs = _raising(error, side_effects=True)

    with pytest.raises(ToolOutcomeUnknownError):
        run(ToolExecutor([work]).execute(call("work")))

    assert len(runs) == 1
