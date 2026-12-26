# tests/unit/llm/test_stream_recovery.py
"""A stream that fails before its first content is retried and falls back; after that it never is."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.core.events import StreamEvent, StreamRaw, StreamStart, UsageEvent
from orqestra.core.types import ChatRequest

BUSY = oq.errors.ServiceUnavailableError("busy")


class Scripted(oq.testing.FakeProvider):
    """Streams the given steps, one list per call: events are sent, exceptions raised, numbers slept."""

    def __init__(self, *calls: list[Any], name: str = "a") -> None:
        super().__init__(name=name)
        self.scripts = list(calls)
        self.opened = 0
        self.closed = 0

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.opened += 1

        try:
            for step in self.scripts.pop(0):
                if isinstance(step, Exception):
                    raise step

                if isinstance(step, (int, float)):
                    await asyncio.sleep(step)
                    continue

                yield step
        finally:
            self.closed += 1


START = StreamStart(model="m")
USAGE = UsageEvent(usage=oq.Usage(input_tokens=5))
TEXT = oq.TextDelta(text="hello")
PING = StreamRaw(data={"type": "ping"})
END = oq.events.StreamEnd(finish_reason="stop")


def client(*providers: oq.testing.FakeProvider, attempts: int = 3, **options: Any) -> oq.LLM:
    options.setdefault("clock", oq.testing.FakeClock())

    return oq.LLM(
        models=[f"{p.name}:m" for p in providers],
        providers={p.name: p for p in providers},
        settings=oq.Settings(),
        retry=oq.Retry(max_attempts=attempts),
        **options,
    )


@pytest.mark.parametrize("before", [[], [START], [START, USAGE], [START, PING]], ids=["nothing", "start", "start+usage", "start+ping"])
def test_failure_before_the_first_content_is_retried_and_invisible(before: list[StreamEvent]) -> None:
    a = Scripted([*before, BUSY], [START, TEXT, END])
    llm = client(a)

    with llm.bus.record() as log:
        stream = llm.stream("x")
        events = list(stream)

    assert [e.type for e in events] == ["stream.start", TEXT.type, END.type]  # one start only, nothing repeated
    assert stream.response.text == "hello"
    assert [(t.kind, t.ok) for t in stream.response.attempts] == [("primary", False), ("retry", True)]
    assert log.types() == ["llm.routed", "llm.request.started", "llm.retry.scheduled", "llm.request.completed"]
    assert a.opened == a.closed == 2


def test_retry_after_is_respected() -> None:
    clock = oq.testing.FakeClock()
    a = Scripted([oq.errors.RateLimitError("slow down", retry_after=7)], [START, TEXT, END])

    assert client(a, clock=clock).stream("x").collect().text == "hello"
    assert clock.sleeps[0] >= 7


def test_falls_back_to_the_next_model_after_the_retries() -> None:
    a, b = Scripted([BUSY], [START, BUSY]), Scripted([START, TEXT, END], name="b")
    llm = client(a, b, attempts=2)

    with llm.bus.record() as log:
        response = llm.stream("x").collect()

    assert response.text == "hello" and response.provider == "b"
    assert [(t.number, t.provider, t.kind) for t in response.attempts] == [(1, "a", "primary"), (2, "a", "retry"), (3, "b", "fallback")]
    assert log.types().count("llm.fallback.triggered") == 1 and "llm.request.failed" not in log.types()
    assert llm.health.snapshots()[0].total_failures == 1


def test_every_model_down_is_one_error() -> None:
    llm = client(Scripted([BUSY]), Scripted([BUSY], name="b"), attempts=1)

    with llm.bus.record() as log, pytest.raises(oq.errors.FallbackExhaustedError) as caught:
        llm.stream("x").collect()

    assert len(caught.value.errors) == 2 and log.types().count("llm.request.failed") == 1


@pytest.mark.parametrize(
    "content",
    [TEXT, oq.ReasoningDelta(text="hmm"), oq.events.ToolCallStart(index=0, id="c", name="t")],
    ids=["text", "reasoning", "tool call"],
)
def test_failure_after_content_is_never_retried(content: StreamEvent) -> None:
    a, b = Scripted([START, content, BUSY], [START, TEXT, END]), Scripted([START, TEXT, END], name="b")
    seen: list[StreamEvent] = []

    with pytest.raises(oq.errors.ServiceUnavailableError):
        for event in client(a, b).stream("x"):
            seen.append(event)  # noqa: PERF402 - keeps what arrived before the error

    assert seen == [START, content] and a.opened == 1 and b.opened == 0


def test_errors_that_cannot_improve_are_not_retried() -> None:
    a = Scripted([oq.errors.InvalidRequestError("bad")], [START, TEXT, END])

    with pytest.raises(oq.errors.InvalidRequestError):
        client(a).stream("x").collect()

    assert a.opened == 1


def test_a_named_model_never_falls_back() -> None:
    a, b = Scripted([BUSY]), Scripted([START, TEXT, END], name="b")

    with pytest.raises(oq.errors.ServiceUnavailableError):
        client(a, b, attempts=1).stream("x", model="a:m").collect()

    assert b.opened == 0


def test_an_empty_answer_is_an_answer() -> None:
    a = Scripted([START, END], [START, TEXT, END])

    assert client(a).stream("x").collect().text == "" and a.opened == 1


@pytest.mark.parametrize("how", ["cancel", "deadline"])
async def test_cancel_and_deadline_stop_the_wait_for_the_first_word(how: str) -> None:
    a = Scripted([START, 30, TEXT])
    llm = client(a, clock=oq.context.SystemClock())
    token = oq.context.CancellationToken()
    started = time.perf_counter()

    if how == "cancel":
        asyncio.get_running_loop().call_later(0.5, token.cancel)
        context, error = oq.RunContext(cancel=token), oq.errors.OperationCancelledError
    else:
        context, error = oq.RunContext(timeout=0.5), oq.errors.AgentTimeoutError

    with pytest.raises(error):
        await llm.astream("x", context=context).collect()

    assert a.opened == 1 and a.closed == 1 and time.perf_counter() - started < 5


async def test_closing_early_releases_the_connection() -> None:
    a = Scripted([START, TEXT, TEXT, END])
    stream = client(a).astream("x")
    await anext(stream)
    await stream.aclose()

    assert a.closed == 1


def test_words_arrive_as_they_are_written() -> None:
    a = Scripted([START, TEXT, 0.3, TEXT, END])
    times = [time.perf_counter() for _ in client(a, clock=oq.context.SystemClock()).stream("x").text()]

    assert times[1] - times[0] > 0.2


def test_tool_loop_streams_recover_too() -> None:
    @oq.tool
    def ping() -> str:
        """Ping."""
        return "pong"

    fake = oq.testing.FakeProvider([BUSY, oq.testing.Reply.tool("ping"), BUSY, "done"], name="a")
    stream = oq.ToolLoop(client(fake), [ping]).stream("x")
    list(stream)

    assert stream.result.text == "done" and fake.calls == 4 and len(stream.result.executions) == 1


def test_anthropic_overload_after_its_ping_is_retried() -> None:
    def sse(*events: dict[str, Any]) -> httpx2.Response:
        return httpx2.Response(200, text="".join(f"data: {json.dumps(event)}\n\n" for event in events))

    start = {"type": "message_start", "message": {"id": "m", "model": "claude", "usage": {"input_tokens": 3}}}
    overloaded = sse(start, {"type": "ping"}, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    answer = sse(
        start,
        {"type": "ping"},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )
    replies = [overloaded, answer]
    provider = oq.providers.get_provider_factory("anthropic")(api_key="k", transport=httpx2.MockTransport(lambda _: replies.pop(0)))
    llm = oq.LLM(
        "anthropic:claude", settings=oq.Settings(), providers={"anthropic": provider},
        retry=oq.Retry(max_attempts=2), clock=oq.testing.FakeClock(),
    )

    response = llm.stream("x").collect()

    assert response.text == "hello" and [a.ok for a in response.attempts] == [False, True]
