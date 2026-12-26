# tests/unit/tools/test_loop.py
"""``run_tools`` and ``ToolLoop``, offline: ``FakeProvider`` plays the model, real tools run."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

import orqestra as oq
from orqestra.testing import Reply


@oq.tool
def get_weather(city: str) -> str:
    """Weather for a city."""
    return f"{city}: 31C"


@oq.tool
def broken(city: str) -> str:
    """Always fails."""
    raise ValueError("no signal")


def build(*replies: Any, tools: Any = (get_weather,), llm_options: dict[str, Any] | None = None, **kw: Any) -> tuple[oq.ToolLoop, oq.testing.FakeProvider]:
    fake = oq.testing.FakeProvider(replies)
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=oq.testing.FakeClock(), retry=oq.Retry(max_attempts=1), **(llm_options or {}))

    return oq.ToolLoop(llm, tools, **kw), fake


def events_of(loop: oq.ToolLoop) -> list[str]:
    seen: list[str] = []
    loop.llm.bus.subscribe(lambda event: seen.append(event.type))

    return seen



# ------------------------------------------------------------------ run_tools
def test_run_tools_keeps_order_and_turns_failures_into_results() -> None:
    calls = [
        oq.ToolCall(name="get_weather", arguments={"city": "Lagos"}),
        oq.ToolCall(name="broken", arguments={"city": "Kano"}),
        oq.ToolCall(name="get_wether", arguments={"city": "Jos"}),
        oq.ToolCall(name="get_weather", arguments={"town": "Jos"}),
    ]
    done = oq.run_tools(calls, [get_weather, broken])

    assert [e.call.id for e in done] == [c.id for c in calls]
    assert [e.is_error for e in done] == [False, True, True, True]
    assert done[0].result.content == "Lagos: 31C"
    assert "no signal" in str(done[1].result.content)
    assert "get_weather" in str(done[2].result.content)  # did you mean


async def test_run_tools_runs_in_parallel_unless_the_tool_says_no() -> None:
    active = peak = 0

    async def work() -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1

        return "ok"

    @oq.tool
    async def free(n: int) -> str:
        """Free."""
        return await work()

    @oq.tool(parallel_safe=False)
    async def alone(n: int) -> str:
        """Alone."""
        return await work()

    for tool, expected in ((free, 3), (alone, 1)):
        peak = 0
        await oq.arun_tools([oq.ToolCall(name=tool.spec.name, arguments={"n": n}) for n in range(3)], [tool])
        assert peak == expected


async def test_run_tools_per_tool_timeout_is_an_error_result() -> None:
    @oq.tool(timeout=0.02)
    async def slow() -> str:
        """Slow."""
        await asyncio.sleep(5)

        return "never"

    (done,) = await oq.arun_tools([oq.ToolCall(name="slow", arguments={})], [slow])

    assert done.is_error and "timed out" in str(done.result.content)


# ----------------------------------------------------------------- happy path
def test_the_model_gets_the_result_and_answers() -> None:
    loop, fake = build(Reply.tool("get_weather", city="Lagos"), "It is 31C.", system="Be brief.")
    result = loop.run("Weather in Lagos?")

    assert result.text == "It is 31C." and result.finished and result.stop_reason == "final"
    assert [type(m).__name__ for m in result.messages] == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert [type(m).__name__ for m in fake.requests[1].messages] == ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage"]
    assert fake.requests[1].messages[-1].text == "Lagos: 31C"
    assert [len(s.executions) for s in result.steps] == [1, 0]
    assert result.usage.input_tokens == sum(s.response.usage.input_tokens for s in result.steps)
    assert "get_weather" in repr(result)
    oq.messages.validate_conversation(result.messages)


def test_an_answer_without_tools_is_one_step() -> None:
    loop, fake = build("hello")

    assert loop.run("hi").text == "hello" and fake.calls == 1


def test_parallel_calls_in_one_turn_are_all_answered_in_order() -> None:
    loop, fake = build(Reply.tools(("get_weather", {"city": "Lagos"}), ("get_weather", {"city": "Accra"})), "done")
    loop.run("both")

    assert [m.text for m in fake.requests[1].messages[-2:]] == ["Lagos: 31C", "Accra: 31C"]


def test_a_failing_tool_does_not_end_the_run() -> None:
    loop, fake = build(Reply.tool("broken", city="Kano"), "Sorry, no signal there.", tools=[broken])
    result = loop.run("Kano?")

    assert result.finished and result.executions[0].is_error
    assert fake.requests[1].messages[-1].is_error is True


def test_the_conversation_can_be_continued_without_a_second_system_prompt() -> None:
    loop, fake = build("one", "two", system="S")
    first = loop.run("a")
    loop.run([*first.messages, oq.user("b")])

    assert [m.role for m in fake.requests[1].messages] == ["system", "user", "assistant", "user"]


def test_typed_output_after_tools() -> None:
    class Weather(BaseModel):
        city: str
        celsius: int

    loop, _ = build(Reply.tool("get_weather", city="Lagos"), '{"city": "Lagos", "celsius": 31}')

    assert loop.run("w", response_format=Weather).parsed == Weather(city="Lagos", celsius=31)


def test_a_forced_tool_choice_applies_to_the_first_call_only() -> None:
    loop, fake = build(Reply.tool("get_weather", city="Lagos"), "ok")
    loop.run("w", tool_choice="required")

    assert [r.tool_choice.mode for r in fake.requests] == ["required", "auto"]


def test_one_loop_serves_concurrent_runs_without_mixing_them() -> None:
    def answer(request: oq.types.ChatRequest) -> Reply | str:
        last = request.messages[-1]

        return f"done {last.text}" if last.role == "tool" else Reply.tool("get_weather", city=last.text)

    loop, _ = build(*[answer] * 20)

    async def main() -> list[str]:
        return [r.text for r in await asyncio.gather(*(loop.arun(f"c{n}") for n in range(10)))]

    assert asyncio.run(main()) == [f"done c{n}: 31C" for n in range(10)]


# --------------------------------------------------------------------- limits
def test_max_steps_raises_and_does_not_run_the_last_calls() -> None:
    ran: list[int] = []

    @oq.tool(side_effects=True)
    def pay(n: int) -> str:
        """Pay."""
        ran.append(n)

        return "paid"

    replies = [Reply.tool("pay", n=n) for n in range(5)]
    loop, fake = build(*replies, tools=[pay], max_steps=2)

    with pytest.raises(oq.errors.MaxIterationsExceededError) as info:
        loop.run("go")

    assert info.value.max_iterations == 2 and fake.calls == 2 and ran == [0]


def test_on_limit_return_gives_a_partial_result_with_a_valid_history() -> None:
    loop, _ = build(*[Reply.tool("get_weather", city=f"c{n}") for n in range(5)], max_steps=2, on_limit="return")
    result = loop.run("go")

    assert result.stop_reason == "max_steps" and not result.finished and len(result.executions) == 1
    assert "Not run" in result.messages[-1].text
    oq.messages.validate_conversation([*result.messages, oq.user("continue")])


def test_the_same_call_with_the_same_result_is_detected() -> None:
    loop, fake = build(*[Reply.tool("get_weather", city="Lagos")] * 10, max_steps=10)

    with pytest.raises(oq.errors.LoopDetectedError) as info:
        loop.run("go")

    assert info.value.tool_names == ["get_weather"] and info.value.repeats == 3 and fake.calls == 4


def test_polling_a_tool_whose_result_changes_is_not_a_loop() -> None:
    count = iter(range(100))

    @oq.tool
    def status() -> int:
        """Status."""
        return next(count)

    loop, _ = build(*[Reply.tool("status")] * 6, "done", tools=[status], max_steps=10)

    assert loop.run("go").text == "done"


def priced(*replies: Any, **kw: Any) -> oq.ToolLoop:
    fake = oq.testing.FakeProvider(replies, prices=oq.catalog.Price(input=1000.0, output=1000.0))  # $0.001 a token
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=oq.testing.FakeClock())

    return oq.ToolLoop(llm, [get_weather], **kw)


def _cheap_input(*replies: Any, **kw: Any) -> oq.ToolLoop:
    """$0.001 an output token, almost nothing for input: each call's worst case is its max_tokens."""
    fake = oq.testing.FakeProvider(replies, prices=oq.catalog.Price(input=0.001, output=1000.0))
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=oq.testing.FakeClock())

    return oq.ToolLoop(llm, [get_weather], **kw)


def test_the_cost_limit_refuses_the_call_that_could_overspend() -> None:
    usage = oq.Usage(input_tokens=1, output_tokens=10)  # $0.01 a call, and max_tokens=10 makes the worst case $0.01 too
    script = [Reply(tool_calls=[oq.ToolCall(name="get_weather", arguments={"city": f"c{n}"})], usage=usage) for n in range(5)]

    with pytest.raises(oq.BudgetExceededError, match="cannot cover this call"):
        _cheap_input(*script, max_cost_usd=0.025).run("go", max_tokens=10)

    result = _cheap_input(*script, max_cost_usd=0.025, on_limit="return").run("go", max_tokens=10)
    assert result.stop_reason == "budget" and len(result.steps) == 2 and len(result.executions) == 2
    assert result.cost_usd == pytest.approx(0.02)  # the third call would have reached $0.03: it was never sent


def test_the_cost_also_counts_toward_the_callers_budget() -> None:
    budget = oq.Budget(max_cost_usd=5)
    priced("hi", max_cost_usd=1).run("go", context=oq.RunContext(budget=budget))

    assert budget.cost_usd > 0 and budget.llm_calls == 1


def test_a_cost_limit_that_cannot_be_checked_is_an_error() -> None:
    loop, _ = build("hi", max_cost_usd=1)

    with pytest.raises(oq.errors.ConfigurationError, match="price"):
        loop.run("go")


# --------------------------------------------------------------------- safety
def test_a_tool_that_needs_approval_is_denied_without_a_handler() -> None:
    ran: list[str] = []

    @oq.tool(needs_approval=True)
    def refund(order: str) -> str:
        """Refund."""
        ran.append(order)

        return "refunded"

    loop, _ = build(Reply.tool("refund", order="A1"), "A person must do it.", tools=[refund])

    assert loop.run("refund A1").executions[0].is_error and ran == []


def test_an_unknown_outcome_stops_the_run() -> None:
    @oq.tool(side_effects=True, timeout=0.02)
    async def charge() -> str:
        """Charge."""
        await asyncio.sleep(5)

        return "x"

    loop, fake = build(Reply.tool("charge"), "never", tools=[charge])

    with pytest.raises(oq.ToolOutcomeUnknownError):
        loop.run("charge")

    assert fake.calls == 1


class Block:
    name = "block"

    async def check(self, content: str, *, stage: str) -> oq.GuardrailResult:
        return oq.GuardrailResult(action="block", reason="no") if "secret" in content else oq.GuardrailResult()


@pytest.mark.parametrize("stage", ["input", "tool_input", "tool_output", "output"])
def test_guardrails_on_the_client_apply_at_every_stage(stage: Any) -> None:
    @oq.tool
    def echo(text: str) -> str:
        """Echo."""
        return "secret" if text == "leak" else text

    hooks = oq.HookManager()
    hooks.add_guardrail(Block(), stages=[stage])
    prompt = "my secret" if stage == "input" else "hi"
    argument = {"tool_input": "secret", "tool_output": "leak"}.get(stage, "x")
    loop, fake = build(Reply.tool("echo", text=argument), "the secret", tools=[echo], llm_options={"hooks": hooks})

    with pytest.raises(oq.errors.GuardrailViolationError):
        loop.run(prompt)

    assert (fake.calls == 0) == (stage == "input")


def test_cancelling_stops_the_run() -> None:
    ctx = oq.RunContext()

    @oq.tool
    def stop() -> str:
        """Stop."""
        ctx.cancel.cancel("user left")

        return "x"

    loop, fake = build(Reply.tool("stop"), "never", tools=[stop])

    with pytest.raises(oq.errors.OperationCancelledError):
        loop.run("go", context=ctx)

    assert fake.calls == 1


# --------------------------------------------------------------------- events
def test_events_describe_the_run() -> None:
    loop, _ = build(Reply.tool("get_weather", city="Lagos"), "ok")
    seen = events_of(loop)
    loop.run("w")

    assert seen[0] == "run.started" and seen[-1] == "run.completed"
    assert seen.count("step.started") == seen.count("step.completed") == 2 and seen.count("tool.completed") == 1


def test_a_callers_run_keeps_its_own_start_and_end() -> None:
    loop, _ = build("ok")
    seen = events_of(loop)
    loop.run("w", context=oq.RunContext(bus=loop.llm.bus))

    assert "run.started" not in seen and "step.started" in seen


def test_a_failed_model_call_is_reported_and_raised() -> None:
    loop, _ = build(oq.errors.AuthenticationError("bad key"))
    seen = events_of(loop)

    with pytest.raises(oq.errors.AuthenticationError):
        loop.run("w")

    assert seen[-1] == "run.failed" and "step.failed" in seen


# ------------------------------------------------------------------ streaming
def script() -> list[Any]:
    return [Reply("Checking. ", tool_calls=[oq.ToolCall(id="c1", name="get_weather", arguments={"city": "Lagos"})]), "It is 31C."]


async def test_streaming_gives_text_tools_and_the_same_result() -> None:
    loop, _ = build(*script())
    stream = loop.astream("w")

    with pytest.raises(RuntimeError):
        _ = stream.result

    items = [item async for item in stream]
    ran = [i for i, item in enumerate(items) if isinstance(item, oq.ToolExecution)]
    text = "".join(i.text for i in items if isinstance(i, oq.TextDelta))

    assert text == "Checking. It is 31C." and len(ran) == 1
    assert stream.result.text == "It is 31C."

    plain, _ = build(*script())
    other = await plain.arun("w")
    assert [m.text for m in stream.result.messages] == [m.text for m in other.messages]


def test_sync_streaming() -> None:
    loop, _ = build(*script())
    stream = loop.stream("w")

    assert "".join(stream.text()) == "Checking. It is 31C." and stream.result.finished


async def test_closing_a_stream_early_cancels_the_run() -> None:
    loop, fake = build(*script())
    seen = events_of(loop)
    stream = loop.astream("w")
    await stream.__anext__()
    await stream.aclose()

    assert seen[-1] == "run.cancelled" and fake.calls == 1


# ------------------------------------------------------------------- mistakes
@pytest.mark.parametrize(
    "make",
    [
        lambda llm: oq.ToolLoop(llm, [], max_steps=0),
        lambda llm: oq.ToolLoop(llm, [], max_repeats=0),
        lambda llm: oq.ToolLoop(llm, [], max_cost_usd=0),
        lambda llm: oq.ToolLoop(llm, [], on_limit="ignore"),
        lambda llm: oq.ToolLoop(llm, oq.tools.ToolExecutor([]), guards=[oq.CallLimit(1)]),
    ],
)
def test_bad_settings_are_refused_when_built(make: Callable[[oq.LLM], Any]) -> None:
    with pytest.raises(ValueError):
        make(build()[0].llm)


def test_options_the_loop_owns_are_refused() -> None:
    loop, _ = build()

    for bad in ({"tools": []}, {"stream": True}):
        with pytest.raises(TypeError):
            loop.run("x", **bad)
