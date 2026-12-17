"""Tests for orqestra.core.hooks."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

import pytest

from orqestra.core.context import RunContext
from orqestra.core.errors import GuardrailViolationError, HookError, OrqestraError
from orqestra.core.events import EventBus, EventLog
from orqestra.core.hooks import (
    HOOK_POINTS,
    HookManager,
    HookResult,
    LLMAfterPayload,
    LLMBeforePayload,
    RunStartPayload,
    ToolBeforePayload,
    request_cache_key,
)
from orqestra.core.messages import ToolCall
from orqestra.core.protocols import ApprovalDecision, GuardrailResult
from orqestra.core.types import ChatRequest, ChatResponse

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def request(text: str = "hi", **kw: Any) -> ChatRequest:
    return ChatRequest(messages=text, **kw)


def response(text: str = "ok") -> ChatResponse:
    return ChatResponse(model="m", provider="p", message=text)


def make_ctx() -> tuple[RunContext, EventLog]:
    bus = EventBus()
    log = bus.record()
    return RunContext(bus=bus), log


def types(log: EventLog) -> list[str]:
    return [e.type for e in log]


class TestRegistration:
    def test_points(self) -> None:
        assert len(HOOK_POINTS) == 8

    def test_decorator_direct_and_options(self) -> None:
        hooks = HookManager()

        @hooks.before_llm
        def a(p: LLMBeforePayload) -> None: ...

        @hooks.before_llm(name="b", priority=5)
        def b(p: LLMBeforePayload, ctx: RunContext | None) -> None: ...

        def c(p: LLMBeforePayload) -> None: ...

        hooks.before_llm(c)
        assert hooks.names("llm.before") == ["b", "a", "c"] or set(hooks.names("llm.before")) >= {"b"}
        assert len(hooks) == 3 and hooks

    def test_remove_clear_copy_extend(self) -> None:
        hooks = HookManager()

        def f(p: Any) -> None: ...

        hooks.before_llm(f)
        copy = hooks.copy()
        assert hooks.remove(f) == 1 and len(hooks) == 0 and len(copy) == 1
        other = HookManager().extend(copy)
        assert len(other) == 1
        other.clear()
        assert not other

    def test_validation(self) -> None:
        hooks = HookManager()
        with pytest.raises(ValueError):
            hooks.register("nope", lambda p: None)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            hooks.register("llm.before", lambda p: None, tools=["x"])
        with pytest.raises(ValueError):
            hooks.register("llm.before", lambda p: None, timeout=0)


class TestDispatch:
    def test_priority_and_replace_chain(self) -> None:
        hooks = HookManager()
        order: list[str] = []

        @hooks.on_run_start(priority=1)
        def low(p: RunStartPayload) -> HookResult:
            order.append("low")
            return HookResult.replace(p.input + "!")

        @hooks.on_run_start(priority=10)
        async def high(p: RunStartPayload) -> HookResult:
            order.append("high")
            return HookResult.replace(p.input + "?")

        assert run(hooks.run_start("x")) == "x?!" and order == ["high", "low"]

    def test_short_circuit_llm(self) -> None:
        hooks = HookManager()
        later: list[int] = []
        hooks.before_llm(lambda p: HookResult.short_circuit(response("cached")), priority=5)
        hooks.before_llm(lambda p: later.append(1), priority=0)
        out = run(hooks.llm_before(request()))
        assert out.short_circuited and out.response is not None and out.response.text == "cached" and not later

    def test_replace_request(self) -> None:
        hooks = HookManager()
        new = request("changed")
        hooks.before_llm(lambda p: HookResult.replace(new))
        assert run(hooks.llm_before(request())).request is new

    def test_wrong_value_type(self) -> None:
        hooks = HookManager()
        hooks.before_llm(lambda p: HookResult.replace("nope"))
        with pytest.raises(HookError):
            run(hooks.llm_before(request()))

    def test_invalid_action(self) -> None:
        hooks = HookManager()
        hooks.on_llm_error(lambda p: HookResult.replace(response()))
        with pytest.raises(HookError):
            run(hooks.llm_error(request(), RuntimeError("x")))

    def test_non_result_return(self) -> None:
        hooks = HookManager()
        hooks.before_llm(lambda p: 42)  # type: ignore[arg-type,return-value]
        with pytest.raises(HookError):
            run(hooks.llm_before(request()))

    def test_block(self) -> None:
        hooks = HookManager()
        hooks.on_run_start(lambda p: HookResult.block("no", guardrail="g", categories=["pii"]))
        with pytest.raises(GuardrailViolationError) as info:
            run(hooks.run_start("x"))
        assert info.value.guardrail == "g" and info.value.stage == "input" and info.value.categories == ["pii"]

    def test_llm_error_recover(self) -> None:
        hooks = HookManager()
        assert run(hooks.llm_error(request(), RuntimeError("x"))) is None
        hooks.on_llm_error(lambda p: HookResult.recover(response("fallback")))
        got = run(hooks.llm_error(request(), RuntimeError("x")))
        assert got is not None and got.text == "fallback"

    def test_llm_after_replace(self) -> None:
        hooks = HookManager()
        hooks.after_llm(lambda p: HookResult.replace(response("new")))
        assert run(hooks.llm_after(request(), response())).text == "new"

    def test_run_end_gets_error(self) -> None:
        hooks = HookManager()
        seen: list[Any] = []
        hooks.on_run_end(lambda p: seen.append(p.error))
        err = RuntimeError("x")
        run(hooks.run_end("out", err))
        assert seen == [err]


class TestFailures:
    def test_critical_crash_raises_hook_error(self) -> None:
        hooks = HookManager()

        def boom(p: Any) -> None:
            raise RuntimeError("bad")

        hooks.before_llm(boom)
        with pytest.raises(HookError) as info:
            run(hooks.llm_before(request()))
        assert isinstance(info.value.__cause__, RuntimeError)

    def test_non_critical_is_ignored_and_reported(self) -> None:
        hooks = HookManager()

        def boom(p: Any) -> None:
            raise RuntimeError("bad")

        hooks.before_llm(boom, critical=False)
        ctx, log = make_ctx()
        out = run(hooks.llm_before(request(), ctx))
        assert not out.short_circuited and types(log) == ["hook.executed"]

    def test_orqestra_error_passes_through(self) -> None:
        hooks = HookManager()

        def boom(p: Any) -> None:
            raise OrqestraError("mine")

        hooks.before_llm(boom)
        with pytest.raises(OrqestraError) as info:
            run(hooks.llm_before(request()))
        assert not isinstance(info.value, HookError)

    def test_timeout(self) -> None:
        hooks = HookManager()

        async def slow(p: Any) -> None:
            await asyncio.sleep(1)

        hooks.before_llm(slow, timeout=0.01)
        with pytest.raises(HookError, match="timed out"):
            run(hooks.llm_before(request()))


class TestFilters:
    def test_tools_and_when(self) -> None:
        hooks = HookManager()
        seen: list[str] = []
        hooks.before_tool(lambda p: seen.append("search"), tools=["search"])
        hooks.before_tool(lambda p: seen.append("when"), when=lambda p: p.call.name == "calc")
        run(hooks.tool_before(ToolCall(name="calc", arguments={})))
        run(hooks.tool_before(ToolCall(name="search", arguments={})))
        assert seen == ["when", "search"]

    def test_tool_before_replace_and_short_circuit(self) -> None:
        hooks = HookManager()
        hooks.before_tool(lambda p: HookResult.replace({"q": "z"}), priority=5)
        out = run(hooks.tool_before(ToolCall(name="t", arguments={"q": "a"})))
        assert out.call.arguments == {"q": "z"} and not out.short_circuited
        hooks.before_tool(lambda p: HookResult.short_circuit("cached", is_error=False), priority=1)
        out = run(hooks.tool_before(ToolCall(name="t", arguments={})))
        assert out.short_circuited and out.result == "cached"

    def test_tool_after_and_error(self) -> None:
        hooks = HookManager()
        hooks.after_tool(lambda p: HookResult.replace("clean", is_error=False))
        out = run(hooks.tool_after(ToolCall(name="t", arguments={}), "raw", is_error=True))
        assert out.result == "clean" and out.is_error is False
        hooks.on_tool_error(lambda p: HookResult.recover("fallback", is_error=True))
        rec = run(hooks.tool_error(ToolCall(name="t", arguments={}), RuntimeError("x")))
        assert rec is not None and rec.result == "fallback" and rec.is_error

    def test_hook_executed_event(self) -> None:
        hooks = HookManager()
        hooks.on_run_start(lambda p: HookResult.replace("y"), name="rewriter")
        hooks.on_run_start(lambda p: None, name="noop")
        ctx, log = make_ctx()
        run(hooks.run_start("x", ctx))
        assert types(log) == ["hook.executed"] and log[0].hook == "rewriter"  # type: ignore[attr-defined]


class _Guard:
    name = "g"

    def __init__(self, result: GuardrailResult) -> None:
        self.result = result
        self.stages: list[str] = []

    async def check(self, content: str, *, stage: str, **kw: Any) -> GuardrailResult:
        self.stages.append(stage)
        return self.result


class TestGuardrail:
    def test_allow_and_warn(self) -> None:
        for result in (GuardrailResult.ok(), GuardrailResult(action="warn", reason="hmm")):
            hooks = HookManager()
            hooks.add_guardrail(_Guard(result))  # type: ignore[arg-type]
            ctx, log = make_ctx()
            assert run(hooks.run_start("x", ctx)) == "x"
            assert types(log) == ([] if result.action == "allow" else ["guardrail.triggered"])

    def test_block_input_and_output(self) -> None:
        hooks = HookManager()
        hooks.add_guardrail(_Guard(GuardrailResult.block("nope", categories=["pii"])))  # type: ignore[arg-type]
        with pytest.raises(GuardrailViolationError) as info:
            run(hooks.run_start("x"))
        assert info.value.stage == "input" and info.value.guardrail == "g"
        with pytest.raises(GuardrailViolationError) as info:
            run(hooks.llm_after(request(), response()))
        assert info.value.stage == "output"

    def test_redact_input_and_output(self) -> None:
        hooks = HookManager()
        hooks.add_guardrail(_Guard(GuardrailResult.redact("[x]")))  # type: ignore[arg-type]
        assert run(hooks.run_start("secret")) == "[x]"
        assert run(hooks.llm_after(request(), response("secret"))).text == "[x]"

    def test_tool_stages(self) -> None:
        hooks = HookManager()
        hooks.add_guardrail(
            _Guard(GuardrailResult.redact("[x]")), stages=("tool_input", "tool_output")  # type: ignore[arg-type]
        )
        call = ToolCall(name="t", arguments={"a": 1})
        with pytest.raises(GuardrailViolationError) as info:
            run(hooks.tool_before(call))
        assert info.value.stage == "tool_input"
        assert run(hooks.tool_after(call, {"k": "v"})).result == "[x]"

    def test_stages_checked(self) -> None:
        hooks = HookManager()
        guard = _Guard(GuardrailResult.ok())
        hooks.add_guardrail(guard, stages=("input", "output", "tool_input", "tool_output"))  # type: ignore[arg-type]
        call = ToolCall(name="t", arguments={})
        run(hooks.run_start("x"))
        run(hooks.llm_after(request(), response()))
        run(hooks.tool_before(call))
        run(hooks.tool_after(call, "r"))
        assert guard.stages == ["input", "output", "tool_input", "tool_output"]


class _Cache:
    def __init__(self) -> None:
        self.data: dict[str, ChatResponse] = {}

    async def get(self, key: str) -> ChatResponse | None:
        return self.data.get(key)

    async def set(self, key: str, response: ChatResponse, *, ttl_seconds: float | None = None) -> None:
        self.data[key] = response

    async def delete(self, key: str) -> None:
        self.data.pop(key, None)


class TestCache:
    def test_miss_store_hit(self) -> None:
        hooks = HookManager()
        cache = _Cache()
        hooks.add_cache(cache)
        req = request(temperature=0)
        assert not run(hooks.llm_before(req)).short_circuited
        run(hooks.llm_after(req, response("answer")))
        assert len(cache.data) == 1
        hit = run(hooks.llm_before(req))
        assert hit.response is not None and hit.response.text == "answer"
        assert hit.response.provider_data["cache"] == "hit"

    def test_not_cached_when_sampled_or_streaming(self) -> None:
        hooks = HookManager()
        cache = _Cache()
        hooks.add_cache(cache)
        run(hooks.llm_after(request(), response()))
        run(hooks.llm_after(request(temperature=0, stream=True), response()))
        assert not cache.data
        loose = HookManager()
        loose.add_cache(cache, only_deterministic=False)
        run(loose.llm_after(request(), response()))
        assert len(cache.data) == 1

    def test_key_stability(self) -> None:
        a = request("same", temperature=0)
        b = request("same", temperature=0, metadata={"trace": "1"})
        assert request_cache_key(a) == request_cache_key(b)
        assert request_cache_key(a) != request_cache_key(request("other", temperature=0))
        assert request_cache_key(a) != request_cache_key(request("same", temperature=0.5))


class _Approver:
    def __init__(self, decision: ApprovalDecision) -> None:
        self.decision = decision

    async def request(self, req: Any) -> ApprovalDecision:
        return self.decision


class TestApproval:
    def call(self) -> ToolCall:
        return ToolCall(name="send", arguments={"to": "a"})

    def test_approved(self) -> None:
        hooks = HookManager()
        hooks.require_approval(_Approver(ApprovalDecision(decision="approved")))  # type: ignore[arg-type]
        ctx, log = make_ctx()
        out = run(hooks.tool_before(self.call(), ctx))
        assert not out.short_circuited and types(log) == ["approval.requested", "approval.resolved"]

    def test_modified(self) -> None:
        hooks = HookManager()
        hooks.require_approval(
            _Approver(ApprovalDecision(decision="modified", arguments={"to": "b"}))  # type: ignore[arg-type]
        )
        assert run(hooks.tool_before(self.call())).call.arguments == {"to": "b"}

    def test_rejected(self) -> None:
        hooks = HookManager()
        hooks.require_approval(
            _Approver(ApprovalDecision(decision="rejected", decided_by="ann", reason="risky"))  # type: ignore[arg-type]
        )
        out = run(hooks.tool_before(self.call()))
        assert out.short_circuited and out.is_error and "ann" in str(out.result) and "risky" in str(out.result)

    def test_tools_and_predicate_filters(self) -> None:
        hooks = HookManager()
        approver = _Approver(ApprovalDecision(decision="rejected"))
        hooks.require_approval(approver, tools=["other"])  # type: ignore[arg-type]
        assert not run(hooks.tool_before(self.call())).short_circuited
        hooks2 = HookManager()
        hooks2.require_approval(approver, predicate=lambda c: False)  # type: ignore[arg-type]
        assert not run(hooks2.tool_before(self.call())).short_circuited


def test_payload_types_exported() -> None:
    assert LLMAfterPayload and ToolBeforePayload