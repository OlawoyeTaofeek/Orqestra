# tests/unit/tools/test_guards.py
"""Tests for orqestra.tools.guards."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

import pytest

from orqestra.core.blocks import ToolCall
from orqestra.core.context import RunContext
from orqestra.tools import (
    AllowTools,
    ArgumentGuard,
    CallLimit,
    DenyTools,
    FunctionGuard,
    GuardDecision,
    GuardRequest,
    ReadOnly,
    evaluate_guards,
    tool,
)

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


@tool(tags=["admin"])
def wipe(target: str) -> str:
    """Wipe."""
    return target


@tool(side_effects=True)
def pay(amount: int) -> str:
    """Pay."""
    return str(amount)


def request(t: Any, ctx: RunContext | None = None, **arguments: Any) -> GuardRequest:
    from orqestra.tools import policy_of

    return GuardRequest(ToolCall(name=t.name, arguments=arguments), t, policy_of(t), ctx)


class Boom:
    name = "boom"

    def check(self, request: GuardRequest) -> GuardDecision:
        raise RuntimeError("broken")


class Wrong:
    name = "wrong"

    def check(self, request: GuardRequest) -> Any:
        return "yes"


def test_allow_and_deny_lists() -> None:
    assert AllowTools(["pay"]).check(request(pay, amount=1)).allowed
    assert not AllowTools(["pay"]).check(request(wipe, target="x")).allowed
    assert not DenyTools(tags=["admin"]).check(request(wipe, target="x")).allowed
    assert DenyTools(["wipe"], reason="no").check(request(wipe, target="x")).reason == "no"
    assert DenyTools(["wipe"]).check(request(pay, amount=1)).allowed

    with pytest.raises(ValueError):
        AllowTools()

    with pytest.raises(ValueError):
        DenyTools()


def test_read_only_blocks_side_effects() -> None:
    assert not ReadOnly().check(request(pay, amount=1)).allowed
    assert ReadOnly().check(request(wipe, target="x")).allowed


def test_call_limit_counts_per_run() -> None:
    limit = CallLimit(2, tool="pay")
    a, b = RunContext(run_id="run_a"), RunContext(run_id="run_b")

    assert limit.check(request(pay, a, amount=1)).allowed
    assert limit.check(request(pay, a, amount=1)).allowed
    assert limit.check(request(wipe, a, target="x")).allowed  # other tool not counted
    denied = limit.check(request(pay, a, amount=1))
    assert denied.action == "deny" and "2" in (denied.reason or "")
    assert limit.check(request(pay, b, amount=1)).allowed  # separate run
    assert limit.used("run_a") == 2

    limit.reset("run_a")
    assert limit.check(request(pay, a, amount=1)).allowed

    limit.reset()
    assert limit.used("run_b") == 0

    with pytest.raises(ValueError):
        CallLimit(-1)


def test_call_limit_ask_action_and_tags() -> None:
    limit = CallLimit(0, tags=["admin"], action="ask")

    assert limit.check(request(wipe, target="x")).action == "ask"
    assert limit.check(request(pay, amount=1)).allowed


def test_argument_guard() -> None:
    guard = ArgumentGuard("pay", when=lambda a: a["amount"] > 100, action="ask", reason="Large payment")

    assert guard.check(request(pay, amount=50)).action == "allow"
    ask = guard.check(request(pay, amount=500))
    assert ask.action == "ask" and ask.reason == "Large payment"
    assert guard.check(request(wipe, target="x")).action == "allow"


def test_evaluate_strictest_wins_and_names_guard() -> None:
    ask = ArgumentGuard("pay", when=lambda a: True, action="ask")
    deny = DenyTools(["pay"])

    assert run(evaluate_guards([], request(pay, amount=1))).action == "allow"
    assert run(evaluate_guards([ask], request(pay, amount=1))).action == "ask"
    result = run(evaluate_guards([ask, deny], request(pay, amount=1)))
    assert result.action == "deny" and result.guard == "deny_tools"


def test_crashing_or_malformed_guard_fails_closed() -> None:
    crashed = run(evaluate_guards([Boom()], request(pay, amount=1)))
    wrong = run(evaluate_guards([Wrong()], request(pay, amount=1)))  # type: ignore[list-item]

    assert crashed.action == "deny" and "boom" in (crashed.reason or "")
    assert wrong.action == "deny" and "GuardDecision" in (wrong.reason or "")


def test_argument_guard_predicate_error_fails_closed() -> None:
    guard = ArgumentGuard("pay", when=lambda a: a["missing"] > 1)

    assert run(evaluate_guards([guard], request(pay, amount=1))).action == "deny"


def test_function_guard_sync_async_and_bool() -> None:
    sync = FunctionGuard(lambda r: r.tool_name != "pay", name="no_pay")

    async def later(r: GuardRequest) -> GuardDecision:
        return GuardDecision.ask("check", "later")

    assert run(evaluate_guards([sync], request(pay, amount=1))).action == "deny"
    assert run(evaluate_guards([sync], request(wipe, target="x"))).action == "allow"
    assert run(evaluate_guards([FunctionGuard(later)], request(pay, amount=1))).action == "ask"


def test_request_helpers() -> None:
    ctx = RunContext(run_id="run_x")
    req = request(pay, ctx, amount=3)

    assert req.run_id == "run_x" and req.tool_name == "pay" and req.arguments == {"amount": 3}
    assert request(pay, None, amount=1).run_id is None
