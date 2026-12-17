# tests/unit/tools/test_decorator.py
"""Tests for orqestra.tools.decorator and orqestra.tools.context."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Coroutine
from typing import Any, Literal, TypeVar

import pytest

import orqestra as oq
from orqestra.core.context import RunContext
from orqestra.core.errors import (
    BudgetExceededError,
    OrqestraError,
    ToolArgumentsError,
    ToolDefinitionError,
    ToolExecutionError,
    ToolFatalError,
    ToolTimeoutError,
)
from orqestra.core.events import EventBus
from orqestra.core.protocols import Tool, ToolContext
from orqestra.core.types import ChatRequest, ToolSpec, coerce_tool
from orqestra.tools import (
    FunctionTool,
    StandaloneToolContext,
    ToolPolicy,
    build_tool_schema,
    ensure_tool,
    is_tool,
    tool,
)

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


@tool
def weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Current weather for a city.

    Args:
        city: City name.
    """
    return f"{city}:{unit}"


@tool(name="lookup", timeout=5, retries=2, retry_delay=0.1, tags=["read"])
async def _lookup(key: str) -> dict[str, str]:
    """Look a key up."""
    return {"key": key}


class TestDeclaration:
    def test_still_an_ordinary_function(self) -> None:
        assert weather("Lagos") == "Lagos:c" and weather("Lagos", unit="f") == "Lagos:f"
        assert weather.__name__ == "weather" and weather.__wrapped__ is weather.fn
        assert weather.__doc__ and "Current weather" in weather.__doc__

    def test_spec_and_metadata(self) -> None:
        assert isinstance(weather, FunctionTool) and weather.name == "weather"
        assert weather.description == "Current weather for a city."
        assert weather.spec.parameters["required"] == ["city"]
        assert weather.spec is weather.spec  # built once
        assert not weather.is_async and _lookup.is_async

    def test_options_become_policy(self) -> None:
        assert _lookup.name == "lookup"
        assert _lookup.policy == ToolPolicy(timeout=5, retries=2, retry_delay=0.1, tags=("read",))
        assert weather.policy == ToolPolicy()

    def test_is_a_tool_and_usable_in_a_request(self) -> None:
        assert isinstance(weather, Tool) and is_tool(weather) and not is_tool(len)
        assert coerce_tool(weather) == weather.spec and isinstance(weather.spec, ToolSpec)
        request = ChatRequest(messages="hi", tools=[weather, _lookup])  # type: ignore[list-item]
        assert [t.name for t in request.tools] == ["weather", "lookup"]

    def test_exported_at_top_level(self) -> None:
        assert oq.tool is tool and oq.tools.FunctionTool is FunctionTool and oq.tools.ToolPolicy is ToolPolicy

    def test_with_policy_copies(self) -> None:
        slower = weather.with_policy(timeout=30, side_effects=True)
        assert slower is not weather and slower.policy.timeout == 30 and slower.policy.side_effects
        assert weather.policy.timeout is None and slower("x") == "x:c"

    def test_definition_errors_at_declaration(self) -> None:
        with pytest.raises(ToolDefinitionError, match="type hint"):

            @tool
            def bad(x):  # type: ignore[no-untyped-def]
                return x

        with pytest.raises(ToolDefinitionError, match="already a tool"):
            tool(weather)  # type: ignore[call-overload]

        for options in ({"timeout": 0}, {"retries": -1}, {"retry_delay": -1}, {"max_result_chars": 0}):
            with pytest.raises(ToolDefinitionError):
                tool(name="x", **options)(lambda: 1)  # type: ignore[call-overload]

    def test_policy_approval_rules(self) -> None:
        assert not ToolPolicy().requires_approval({}) and ToolPolicy(needs_approval=True).requires_approval({})
        big = ToolPolicy(needs_approval=lambda args: args["amount"] > 100)
        assert big.requires_approval({"amount": 500}) and not big.requires_approval({"amount": 5})

    def test_safe_to_retry(self) -> None:
        assert ToolPolicy().safe_to_retry
        assert not ToolPolicy(side_effects=True).safe_to_retry
        assert ToolPolicy(side_effects=True, idempotent=True).safe_to_retry


class TestInvoke:
    def test_sync_and_async(self) -> None:
        assert run(weather.invoke({"city": "Abuja"})) == "Abuja:c"
        assert run(_lookup.invoke({"key": "k"})) == {"key": "k"}

    def test_arguments_validated_and_coerced(self) -> None:
        @tool
        def add(a: int, b: int) -> int:
            return a + b

        assert run(add.invoke({"a": "2", "b": 3})) == 5
        with pytest.raises(ToolArgumentsError, match="b: required"):
            run(add.invoke({"a": 1}))

    def test_sync_runs_in_a_worker_thread(self) -> None:
        seen: list[int] = []

        @tool
        def where() -> str:
            seen.append(threading.get_ident())
            return "ok"

        @tool(run_sync_in_thread=False)
        def inline() -> str:
            seen.append(threading.get_ident())
            return "ok"

        async def main() -> int:
            await where.invoke({})
            await inline.invoke({})
            return threading.get_ident()

        loop_thread = run(main())
        assert seen[0] != loop_thread and seen[1] == loop_thread

    def test_sync_tool_does_not_block_the_loop(self) -> None:
        @tool
        def slow() -> str:
            time.sleep(0.2)
            return "done"

        async def main() -> float:
            ticks = 0

            async def ticker() -> None:
                nonlocal ticks
                while True:
                    await asyncio.sleep(0.01)
                    ticks += 1

            task = asyncio.create_task(ticker())
            await slow.invoke({})
            task.cancel()
            return ticks

        assert run(main()) > 5

    def test_sync_wrapper_returning_awaitable(self) -> None:
        async def inner(x: int) -> int:
            return x * 2

        def outer(x: int) -> Any:
            return inner(x)

        assert run(tool(outer).invoke({"x": 4})) == 8


class TestErrors:
    def test_unexpected_exception_wrapped(self) -> None:
        @tool
        def boom(x: int) -> int:
            raise ValueError("bad value")

        with pytest.raises(ToolExecutionError) as info:
            run(boom.invoke({"x": 1}))
        assert info.value.tool_name == "boom" and isinstance(info.value.raw_error, ValueError)
        assert "ValueError: bad value" in info.value.message and info.value.__cause__ is info.value.raw_error

    def test_tool_errors_pass_through_and_get_named(self) -> None:
        @tool
        async def fatal() -> None:
            raise ToolFatalError("corrupt state")

        with pytest.raises(ToolFatalError) as info:
            run(fatal.invoke({}))
        assert info.value.tool_name == "fatal" and info.value.message == "corrupt state"

    def test_other_orqestra_errors_pass_through(self) -> None:
        @tool
        def stop() -> None:
            raise BudgetExceededError("over")

        with pytest.raises(BudgetExceededError):
            run(stop.invoke({}))

    def test_timeout(self) -> None:
        @tool(timeout=0.05)
        async def sleepy() -> None:
            await asyncio.sleep(5)

        with pytest.raises(ToolTimeoutError) as info:
            run(sleepy.invoke({}))
        assert info.value.retryable and info.value.timeout == 0.05 and "0.05 seconds" in info.value.message

    def test_timeout_raised_inside_the_function(self) -> None:
        @tool
        async def slow_api() -> None:
            raise TimeoutError("upstream")

        with pytest.raises(ToolTimeoutError) as info:
            run(slow_api.invoke({}))
        assert info.value.tool_name == "slow_api" and info.value.retryable

    def test_cancellation_is_not_swallowed(self) -> None:
        @tool
        async def forever() -> None:
            await asyncio.sleep(10)

        async def main() -> None:
            task = asyncio.create_task(forever.invoke({}))
            await asyncio.sleep(0.01)
            task.cancel()
            await task

        with pytest.raises(asyncio.CancelledError):
            run(main())

    def test_error_is_an_orqestra_error(self) -> None:
        @tool
        def boom() -> None:
            raise RuntimeError("x")

        with pytest.raises(OrqestraError):
            run(boom.invoke({}))


class TestContext:
    def test_context_passed_through(self) -> None:
        received: list[Any] = []

        @tool
        def f(q: str, ctx: ToolContext) -> str:
            received.append(ctx)
            return q

        marker: Any = StandaloneToolContext("f", {"q": "x"}, attempt=3)
        run(f.invoke({"q": "x"}, marker))
        assert received == [marker] and received[0].attempt == 3

    def test_standalone_context_supplied_when_missing(self) -> None:
        @tool
        def f(q: str, ctx: ToolContext) -> tuple[str, str, int]:
            return ctx.call_id, ctx.idempotency_key, ctx.attempt

        call_id, key, attempt = run(f.invoke({"q": "x"}))
        _, key2, _ = run(f.invoke({"q": "x"}))
        _, key3, _ = run(f.invoke({"q": "y"}))
        assert call_id.startswith("call_") and key == key2 != key3 and attempt == 1

    def test_standalone_emit_reaches_the_ambient_run(self) -> None:
        from orqestra.core.events import CustomEvent

        bus = EventBus()
        log = bus.record()
        ctx = RunContext(bus=bus)

        @tool
        def f(ctx: ToolContext) -> str:
            ctx.emit(CustomEvent(name="inside"))
            return "ok"

        with ctx.activate():
            run(f.invoke({}))
        StandaloneToolContext().emit(CustomEvent(name="ignored"))  # no run: silent
        assert [e.type for e in log] == ["custom"] and log[0].name == "inside"  # type: ignore[attr-defined]


class TestEnsureTool:
    def test_passthrough_and_wrapping(self) -> None:
        assert ensure_tool(weather) is weather

        def plain(x: int) -> int:
            """Plain."""
            return x

        wrapped = ensure_tool(plain)
        assert isinstance(wrapped, FunctionTool) and wrapped.name == "plain"
        assert run(wrapped.invoke({"x": 2})) == 2

    def test_custom_tool_object_accepted(self) -> None:
        class Custom:
            spec = ToolSpec(name="custom")

            async def invoke(self, arguments: Any, context: Any = None) -> str:
                return "hi"

        custom = Custom()
        assert ensure_tool(custom) is custom

    def test_rejects_other_values(self) -> None:
        with pytest.raises(ToolDefinitionError):
            ensure_tool(42)


def test_schema_attached() -> None:
    assert weather.schema.parameters == build_tool_schema(weather.fn).parameters
