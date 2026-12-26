# tests/unit/llm/test_fake.py
"""Tests for the fake provider (orqestra.llm.providers.fake)."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

import pytest

from orqestra.core.errors import RateLimitError, StreamInterruptedError
from orqestra.core.events import StreamAccumulator, TextDelta
from orqestra.core.types import ChatRequest, ChatResponse
from orqestra.testing import FakeProvider, Reply

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def req(text: str = "hi") -> ChatRequest:
    return ChatRequest(messages=text, model="m")


def test_script_is_used_in_order_then_default() -> None:
    fake = FakeProvider(["one", "two"], default_reply="done")

    assert [run(fake.chat(req())).text for _ in range(3)] == ["one", "two", "done"]
    assert fake.calls == 3 and fake.requests[0].messages[0].text == "hi"


def test_errors_are_raised() -> None:
    fake = FakeProvider([RateLimitError("slow")])

    with pytest.raises(RateLimitError):
        run(fake.chat(req()))


def test_tool_reply_sets_finish_reason() -> None:
    response = run(FakeProvider([Reply.tool("search", q="x")]).chat(req()))

    assert response.finish_reason == "tool_calls" and response.tool_calls[0].arguments == {"q": "x"}


def test_function_reply_sees_the_request() -> None:
    fake = FakeProvider([lambda r: f"echo {r.messages[-1].text}"])

    assert run(fake.chat(req("abc"))).text == "echo abc"


def test_full_response_passes_through() -> None:
    canned = ChatResponse(model="m", provider="x", message="canned")

    assert run(FakeProvider([canned]).chat(req())) is canned


def test_stream_folds_back_into_the_same_response() -> None:
    async def go() -> ChatResponse:
        fake = FakeProvider(["hello streaming world"], chunk_size=4)
        acc = StreamAccumulator()
        pieces = []

        async for event in fake.stream(req()):
            acc.add(event)
            pieces.append(event)

        assert sum(isinstance(e, TextDelta) for e in pieces) > 3

        return acc.to_response()

    assert run(go()).text == "hello streaming world"


def test_stream_can_break_midway() -> None:
    fake = FakeProvider([Reply("abcdefghij", error=ConnectionError("dropped"), fail_after=2)], chunk_size=2)

    async def go() -> None:
        async for _ in fake.stream(req()):
            pass

    with pytest.raises(StreamInterruptedError) as info:
        run(go())

    assert info.value.partial_text == "abcd"


def test_add_and_name() -> None:
    fake = FakeProvider(name="mock").add("x")

    assert fake.name == "mock" and run(fake.chat(req())).provider == "mock"
