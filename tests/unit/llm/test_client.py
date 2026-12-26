# tests/unit/llm/test_client.py
"""Tests for orqestra.llm.client."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from orqestra.core.context import Budget, FakeClock, RunContext
from orqestra.core.errors import (
    BudgetExceededError,
    InvalidModelReferenceError,
    OperationCancelledError,
    RateLimitError,
    StreamInterruptedError,
    StructuredOutputError,
    UnknownProviderError,
    UnsupportedFeatureError,
)
from orqestra.core.events import EventBus, StreamEnd, TextDelta
from orqestra.core.hooks import HookManager, HookResult
from orqestra.core.settings import Settings
from orqestra.core.types import ChatRequest, ChatResponse, ModelCapabilities
from orqestra.llm import LLM
from orqestra.providers import BaseProvider, OllamaProvider
from orqestra.routing import Retry
from orqestra.testing import FakeProvider, Reply

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def make(*replies: Any, **kw: Any) -> tuple[LLM, FakeProvider]:
    fake = FakeProvider(list(replies), **kw.pop("fake_kw", {}))
    bus = EventBus()
    kw.setdefault("retry", Retry(max_attempts=1))  # these tests are about a single call; test_retry.py covers retrying
    llm = LLM("fake:test-model", settings=Settings(), providers={"fake": fake}, bus=bus, clock=FakeClock(), **kw)

    return llm, fake


class Person(BaseModel):
    name: str
    age: int = 0


# ----------------------------------------------------------------------- chat
def test_chat_returns_a_response_with_an_attempt_record() -> None:
    llm, fake = make("hello")
    response = llm.chat("hi")

    assert response.text == "hello" and response.provider == "fake" and response.model == "test-model"
    assert [a.status for a in response.attempts] == ["success"] and response.latency_ms is not None
    assert fake.requests[0].model == "test-model"


def test_achat_and_chat_agree() -> None:
    llm, _ = make("a", "a")

    assert run(llm.achat("x")).text == llm.chat("x").text


def test_sync_chat_works_inside_a_running_event_loop() -> None:
    llm, _ = make("from jupyter")

    async def notebook_cell() -> str:
        return llm.chat("hi").text  # a notebook calls the sync API from inside a running loop

    assert run(notebook_cell()) == "from jupyter"


def test_system_option_prepends_a_system_message() -> None:
    llm, fake = make("ok")
    llm.chat("hi", system="be brief")

    assert [m.role for m in fake.requests[0].messages] == ["system", "user"]


def test_options_become_request_fields() -> None:
    llm, fake = make("ok")
    llm.chat("hi", temperature=0.3, max_tokens=20)

    assert fake.requests[0].temperature == 0.3 and fake.requests[0].max_tokens == 20


def test_chat_request_object_is_accepted() -> None:
    llm, fake = make("ok")
    llm.chat(ChatRequest(messages="hi", temperature=0.5))

    assert fake.requests[0].model == "test-model" and fake.requests[0].temperature == 0.5


def test_per_call_model_override() -> None:
    llm, fake = make("ok")
    llm.chat("hi", model="fake:other")

    assert fake.requests[0].model == "other"


def test_ollama_style_model_tags_survive() -> None:
    fake = FakeProvider(["ok"], name="ollama")
    llm = LLM("ollama:llama3.2:3b", settings=Settings(), providers={"ollama": fake})
    llm.chat("hi")

    assert fake.requests[0].model == "llama3.2:3b"


def test_unknown_provider_and_missing_model() -> None:
    with pytest.raises(UnknownProviderError):
        LLM("nonesuch:m", settings=Settings()).chat("hi")

    with pytest.raises(InvalidModelReferenceError):
        LLM(settings=Settings()).chat("hi")


# -------------------------------------------------------------------- settings
def test_models_and_defaults_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    settings = Settings.from_dict(
        {
            "llm": {
                "temperature": 0.2,
                "models": [{"id": "fast", "model": "groq:llama-3.1-8b-instant", "max_tokens": 77, "base_url": "http://groq.test/v1"}],
            }
        }
    )
    llm = LLM("fast", settings=settings)
    target = llm._resolve(None)

    assert isinstance(target.provider, BaseProvider)
    assert target.provider.name == "groq" and target.model == "llama-3.1-8b-instant"
    assert target.defaults["temperature"] == 0.2 and target.defaults["max_tokens"] == 77
    assert target.provider.base_url == "http://groq.test/v1" and target.provider.api_key == "gk"


def test_openai_compatible_service_through_provider_type() -> None:
    settings = Settings.from_dict(
        {"providers": {"vllm": {"type": "openai_compat", "base_url": "http://gpu:8000/v1", "api_key": "${VLLM_KEY:-none}"}}}
    )
    provider = LLM("vllm:qwen", settings=settings)._resolve(None).provider
    assert isinstance(provider, BaseProvider)

    assert provider.name == "vllm" and provider.base_url == "http://gpu:8000/v1"


def test_ollama_needs_no_credentials() -> None:
    assert isinstance(LLM("ollama:llama3.2", settings=Settings())._resolve(None).provider, OllamaProvider)


# --------------------------------------------------------- capabilities (local)
def test_capability_mismatch_is_raised_before_the_network() -> None:
    caps = ModelCapabilities(tools=False)
    fake = FakeProvider(["never"], capabilities=caps)
    llm = LLM("fake:m", settings=Settings(), providers={"fake": fake})

    with pytest.raises(UnsupportedFeatureError):
        llm.chat("hi", tools=[{"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}])

    assert fake.calls == 0


def test_invalid_conversation_is_rejected_locally() -> None:
    from orqestra.core.errors import ConversationError

    llm, fake = make("never")

    with pytest.raises(ConversationError):
        llm.chat([{"role": "tool", "tool_call_id": "x", "content": "orphan"}])

    assert fake.calls == 0


# ------------------------------------------------------------------- structured
def test_structured_output_is_parsed_into_the_class() -> None:
    llm, _ = make('{"name": "Ada Lovelace", "age": 36}')
    response = llm.chat("Ada Lovelace was 36.", response_format=Person)

    assert response.parsed == Person(name="Ada Lovelace", age=36)


def test_structured_output_survives_strict_mode_nulls() -> None:
    llm, _ = make('{"name": "Ada", "age": null}')

    assert llm.chat("x", response_format=Person).parsed == Person(name="Ada", age=0)


def test_json_mode_gives_a_dict() -> None:
    llm, _ = make('{"a": [1, 2]}')

    assert llm.chat("x", response_format="json").parsed == {"a": [1, 2]}


def test_bad_structured_output_raises_with_the_text() -> None:
    llm, _ = make("I cannot do that")

    with pytest.raises(StructuredOutputError) as info:
        llm.chat("x", response_format=Person)

    assert info.value.text == "I cannot do that"


def test_truncated_structured_output_is_explained() -> None:
    llm, _ = make(Reply('{"name": "Ad', finish_reason="length"))

    with pytest.raises(StructuredOutputError, match="cut off"):
        llm.chat("x", response_format=Person)


def test_tool_call_reply_is_not_parsed_as_structured_output() -> None:
    llm, _ = make(Reply.tool("lookup", q="x"))
    spec = {"name": "lookup", "description": "d", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}

    assert llm.chat("x", response_format=Person, tools=[spec]).parsed is None


# ------------------------------------------------------------------ run context
def test_events_budget_and_usage_are_recorded() -> None:
    llm, _ = make("hello")
    log = llm.bus.record()
    budget = Budget(max_llm_calls=5)
    ctx = RunContext(bus=llm.bus, clock=llm.clock, budget=budget)
    llm.chat("hi", context=ctx)

    assert log.types() == ["llm.request.started", "llm.request.completed"]
    assert budget.llm_calls == 1 and budget.input_tokens > 0 and ctx.usage.total_tokens > 0


def test_budget_stops_the_next_call() -> None:
    llm, fake = make("a", "b")
    ctx = RunContext(bus=llm.bus, clock=llm.clock, budget=Budget(max_llm_calls=1))
    llm.chat("one", context=ctx)

    with pytest.raises(BudgetExceededError):
        llm.chat("two", context=ctx)

    assert fake.calls == 1


def test_cancelled_run_never_calls_the_provider() -> None:
    llm, fake = make("never")
    ctx = RunContext(bus=llm.bus, clock=llm.clock)
    ctx.cancel.cancel()

    with pytest.raises(OperationCancelledError):
        llm.chat("hi", context=ctx)

    assert fake.calls == 0


def test_cancellation_interrupts_a_slow_call() -> None:
    class Slow(FakeProvider):
        async def chat(self, request: ChatRequest) -> ChatResponse:
            await asyncio.sleep(5)

            return await super().chat(request)

    llm = LLM("fake:m", settings=Settings(), providers={"fake": Slow()})
    ctx = RunContext()

    async def go() -> None:
        task = asyncio.ensure_future(llm.achat("hi", context=ctx))
        await asyncio.sleep(0.05)
        ctx.cancel.cancel("stop")
        await task

    with pytest.raises(OperationCancelledError):
        run(go())


def test_failure_emits_event_and_raises_the_provider_error() -> None:
    llm, _ = make(RateLimitError("slow down"))
    log = llm.bus.record()

    with pytest.raises(RateLimitError):
        llm.chat("hi")

    assert log.types() == ["llm.request.started", "llm.request.failed"]


def test_foreign_exceptions_are_converted() -> None:
    llm, _ = make(ConnectionError("down"))

    with pytest.raises(Exception) as info:
        llm.chat("hi")

    assert getattr(info.value, "retryable", False) is True


# ---------------------------------------------------------------------- hooks
def test_before_hook_can_answer_without_calling_the_provider() -> None:
    hooks = HookManager()
    hooks.before_llm(lambda p: HookResult.short_circuit(ChatResponse(model="m", provider="cache", message="cached")))
    llm, fake = make("never", hooks=hooks)
    response = llm.chat("hi")

    assert response.text == "cached" and fake.calls == 0


def test_after_hook_can_rewrite_the_response() -> None:
    hooks = HookManager()
    hooks.after_llm(lambda p: HookResult.replace(p.response.evolve(message="rewritten")))
    llm, _ = make("original", hooks=hooks)

    assert llm.chat("hi").text == "rewritten"


def test_error_hook_can_recover() -> None:
    hooks = HookManager()
    hooks.on_llm_error(lambda p: HookResult.recover(ChatResponse(model="m", provider="backup", message="saved")))
    llm, _ = make(RateLimitError("x"), hooks=hooks)

    assert llm.chat("hi").text == "saved"


# ------------------------------------------------------------------- streaming
def test_sync_stream_yields_events_then_exposes_the_response() -> None:
    llm, _ = make("streamed answer", fake_kw={"chunk_size": 3})
    stream = llm.stream("hi")
    events = list(stream)

    assert isinstance(events[-1], StreamEnd) and "".join(e.text for e in events if isinstance(e, TextDelta)) == "streamed answer"
    assert stream.response.text == "streamed answer" and stream.response.attempts[0].ok


def test_sync_stream_text_helper() -> None:
    llm, _ = make("abcdef", fake_kw={"chunk_size": 2})

    assert list(llm.stream("hi").text()) == ["ab", "cd", "ef"]


def test_async_stream_text_collect_and_response_guard() -> None:
    llm, _ = make("one two", "three")

    async def go() -> tuple[str, str]:
        first = llm.astream("a")

        with pytest.raises(RuntimeError, match="not finished"):
            first.response  # noqa: B018

        pieces = [text async for text in first.text()]
        second = await llm.astream("b").collect()

        return "".join(pieces), second.text

    assert run(go()) == ("one two", "three")


def test_stream_parses_structured_output() -> None:
    llm, _ = make('{"name": "Ada"}')
    stream = llm.stream("x", response_format=Person)
    stream.collect()

    assert stream.response.parsed == Person(name="Ada")


def test_stream_failure_midway_keeps_partial_text() -> None:
    llm, _ = make(Reply("abcdefgh", error=ConnectionError("cut"), fail_after=2), fake_kw={"chunk_size": 2})
    log = llm.bus.record()
    stream = llm.stream("hi")

    with pytest.raises(StreamInterruptedError) as info:
        stream.collect()

    assert info.value.partial_text == "abcd" and log.types()[-1] == "llm.request.failed"


def test_stream_served_from_a_hook_looks_normal() -> None:
    hooks = HookManager()
    hooks.before_llm(lambda p: HookResult.short_circuit(ChatResponse(model="m", provider="cache", message="cached")))
    llm, _ = make("never", hooks=hooks)
    stream = llm.stream("hi")
    events = list(stream)

    assert events[0].type == "stream.start" and stream.response.text == "cached"


# --------------------------------------------------------------------- cleanup
def test_close_closes_providers_it_built(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq:m", settings=Settings())
    provider = llm._resolve(None).provider

    assert provider in llm._built.values()
    llm.close()
    assert not llm._built


def test_context_manager() -> None:
    with LLM("ollama:m", settings=Settings()) as llm:
        llm._resolve(None)

    assert not llm._built
