# tests/unit/llm/test_regex_output.py
"""``response_format`` of type regex: the type itself, the Together wire format, routing past models that cannot do it,
and the client-side check that the answer matches. Offline."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx2
import pytest

from orqestra.core.context import FakeClock
from orqestra.core.errors import (
    InvalidRequestError,
    StructuredOutputError,
    UnsupportedFeatureError,
    UnsupportedParameterError,
)
from orqestra.core.events import EventBus
from orqestra.core.messages import user
from orqestra.core.settings import Settings
from orqestra.core.types import ChatRequest, ModelCapabilities, ResponseFormat
from orqestra.llm import LLM, Model
from orqestra.llm.providers.anthropic.translate import build_request
from orqestra.providers import AnthropicProvider, OpenAIChatProvider, TogetherProvider
from orqestra.routing import Retry
from orqestra.testing import FakeProvider, Reply

PATTERN = "(positive|neutral|negative)"


def together(text: str, seen: list[dict[str, Any]] | None = None) -> TogetherProvider:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if seen is not None:
            seen.append(json.loads(request.content))

        body = {
            "id": "c",
            "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 2},
        }

        return httpx2.Response(200, json=body)

    return TogetherProvider(api_key="k", transport=httpx2.MockTransport(handler))


def llm_with(providers: dict[str, Any], *models: Model) -> LLM:
    return LLM(models=list(models), settings=Settings(), providers=providers, bus=EventBus(), clock=FakeClock(), retry=Retry(max_attempts=1))


# ---- the type ---------------------------------------------------------------
def test_regex_format_forms() -> None:
    assert ResponseFormat.regex(PATTERN).pattern == PATTERN
    assert ResponseFormat.coerce(re.compile(PATTERN)).type == "regex"
    assert ResponseFormat.coerce({"type": "regex", "pattern": PATTERN}).pattern == PATTERN
    assert ChatRequest(messages=[user("x")], response_format=re.compile(PATTERN)).wants_structured_output


def test_regex_format_is_validated() -> None:
    with pytest.raises(InvalidRequestError, match="needs a pattern"):
        ResponseFormat(type="regex")

    with pytest.raises(InvalidRequestError, match="not a valid regular expression"):
        ResponseFormat.regex("(unclosed")

    with pytest.raises(InvalidRequestError, match="does not take a pattern"):
        ResponseFormat(type="json_object", pattern="x")


def test_capability_flag() -> None:
    assert ModelCapabilities.unverified().regex_output
    assert not ModelCapabilities(tools=True).regex_output
    assert ModelCapabilities(tools=True, regex_output=True).supports("regex_output")

    request = ChatRequest(messages=[user("x")], response_format=ResponseFormat.regex(PATTERN))

    assert ModelCapabilities(tools=True).problems(request) == ["regex_output"]
    assert ModelCapabilities(tools=True, regex_output=True).problems(request) == []


# ---- the wire ---------------------------------------------------------------
def test_together_sends_the_regex_and_the_client_returns_the_match() -> None:
    seen: list[dict[str, Any]] = []
    llm = llm_with({"together": together("positive", seen)}, Model("together:meta-llama/Llama-3.3-70B-Instruct-Turbo"))
    r = llm.chat("Wow. I loved the movie!", response_format=ResponseFormat.regex(PATTERN))

    assert seen[0]["response_format"] == {"type": "regex", "pattern": PATTERN}
    assert r.text == "positive"
    assert r.parsed == "positive"


def test_trailing_whitespace_is_tolerated_but_other_text_is_not() -> None:
    llm = llm_with({"together": together("positive\n")}, Model("together:m"))

    assert llm.chat("x", response_format=ResponseFormat.regex(PATTERN)).parsed == "positive"

    chatty = llm_with({"together": together("I think it is positive")}, Model("together:m"))

    with pytest.raises(StructuredOutputError, match="does not match"):
        chatty.chat("x", response_format=ResponseFormat.regex(PATTERN))


def test_anthropic_and_openai_refuse_a_regex() -> None:
    request = ChatRequest(messages=[user("x")], model="claude-haiku-5-5", response_format=ResponseFormat.regex(PATTERN))

    with pytest.raises(UnsupportedFeatureError) as info:
        build_request(request, model="claude-haiku-5-5", stream=False)

    assert info.value.features == ["regex_output"]

    openai = OpenAIChatProvider(api_key="k")

    with pytest.raises(UnsupportedFeatureError):
        openai.build_payload(request.evolve(model="gpt-4o-mini"), stream=False)


# ---- routing ----------------------------------------------------------------
def test_router_skips_models_that_cannot_do_regex() -> None:
    seen: list[dict[str, Any]] = []
    anthropic = AnthropicProvider(api_key="k", transport=httpx2.MockTransport(lambda r: httpx2.Response(500)))
    openai = OpenAIChatProvider(api_key="k", transport=httpx2.MockTransport(lambda r: httpx2.Response(500)))
    llm = llm_with(
        {"anthropic": anthropic, "openai": openai, "together": together("neutral", seen)},
        Model("anthropic:claude-haiku-5-5", id="claude"),
        Model("openai:gpt-4o-mini", id="openai"),
        Model("together:meta-llama/Llama-3.3-70B-Instruct-Turbo", id="together"),
    )
    r = llm.chat("It was fine.", response_format=ResponseFormat.regex(PATTERN))

    assert r.routing is not None
    assert r.provider == "together"
    assert [a.kind for a in r.attempts] == ["primary"]  # the other two were never called
    assert len(seen) == 1


def test_fake_provider_with_capabilities_is_filtered_too() -> None:
    plain = FakeProvider([Reply(text="x")], name="plain", capabilities=ModelCapabilities(tools=True, structured_output=True))
    capable = FakeProvider([Reply(text="negative")], name="capable", capabilities=ModelCapabilities(tools=True, structured_output=True, regex_output=True))
    llm = llm_with({"plain": plain, "capable": capable}, Model("plain:a", id="a"), Model("capable:b", id="b"))
    r = llm.chat("x", response_format=ResponseFormat.regex(PATTERN))

    assert r.text == "negative"
    assert not plain.requests


def test_route_helpers_are_never_none() -> None:
    llm = llm_with({"together": together("positive")}, Model("together:m"))
    r = llm.chat("x")

    assert r.route == ["m"] or r.route == [r.routing.chain[0]] if r.routing else r.route == []
    assert isinstance(r.route_reason, str)
    assert r.evolve(routing=None).route == []
    assert r.evolve(routing=None).route_reason == ""


# ---- a shared default temperature must not break a model that rejects it ----
def test_shared_temperature_is_left_off_models_that_reject_it() -> None:
    seen: list[dict[str, Any]] = []

    def claude(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        body = {"id": "m", "model": "claude-haiku-5-5", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 1}}

        return httpx2.Response(200, json=body)

    provider = AnthropicProvider(api_key="k", transport=httpx2.MockTransport(claude))
    settings = Settings.model_validate({"llm": {"temperature": 0.2}})
    llm = LLM(models=Model("anthropic:claude-haiku-5-5"), settings=settings, providers={"anthropic": provider}, bus=EventBus(), clock=FakeClock(), retry=Retry(max_attempts=1))

    assert llm.chat("hi").text == "ok"
    assert "temperature" not in seen[0]


def test_temperature_set_on_the_model_or_the_call_is_still_refused() -> None:
    provider = AnthropicProvider(api_key="k", transport=httpx2.MockTransport(lambda r: httpx2.Response(500)))

    def build(model: Model) -> LLM:
        return LLM(models=model, settings=Settings(), providers={"anthropic": provider}, bus=EventBus(), clock=FakeClock(), retry=Retry(max_attempts=1))

    with pytest.raises(UnsupportedParameterError):
        build(Model("anthropic:claude-haiku-5-5", temperature=0.2)).chat("hi")

    with pytest.raises(UnsupportedParameterError):
        build(Model("anthropic:claude-haiku-5-5")).chat("hi", temperature=0.2)
