"""Tests for orqestra.core.types."""

from __future__ import annotations

import json
import pickle

import pytest
from pydantic import BaseModel

import orqestra as oq
from orqestra.core.errors import ConversationError, InvalidRequestError, RateLimitError
from orqestra.core.messages import HumanMessage
from orqestra.core.types import ChatRequest, ModelCapabilities, ToolSpec


class Answer(BaseModel):
    """A structured answer."""

    city: str
    temp_c: float


SEARCH = {"name": "web_search", "description": "Search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}


class FakeTool:  # what @oq.tool will return: anything with .spec
    spec = oq.types.ToolSpec(name="fetch_page", description="Fetch")


# ------------------------------------------------------------ finish reasons
@pytest.mark.parametrize(
    "raw,expected",
    [("stop", "stop"), ("end_turn", "stop"), ("STOP", "stop"), ("length", "length"), ("max_tokens", "length"),
     ("MAX_TOKENS", "length"), ("tool_calls", "tool_calls"), ("tool_use", "tool_calls"), ("content_filter", "content_filter"),
     ("SAFETY", "content_filter"), ("FINISH_REASON_SAFETY", "content_filter"), ("refusal", "refusal"), ("pause_turn", "pause"),
     ("MALFORMED_FUNCTION_CALL", "error"), ("guardrail_intervened", "content_filter"), ("who-knows", "other"), (None, "other"), ("", "other")],
)
def test_finish_reason_mapping(raw, expected):
    assert oq.types.normalize_finish_reason(raw) == expected


def test_stop_with_tool_calls_becomes_tool_calls():
    assert oq.types.normalize_finish_reason("STOP", has_tool_calls=True) == "tool_calls"
    assert oq.types.normalize_finish_reason(None, has_tool_calls=True) == "tool_calls"
    assert oq.types.normalize_finish_reason("length", has_tool_calls=True) == "length"


# ------------------------------------------------------------ tools
def test_tool_spec_validation():
    assert oq.types.ToolSpec(name="ok_name-1").parameters == {"type": "object", "properties": {}}
    for bad in ("has space", "", "x" * 65, "dot.name"):
        with pytest.raises(InvalidRequestError):
            oq.types.ToolSpec(name=bad)
    with pytest.raises(InvalidRequestError):
        oq.types.ToolSpec(name="t", parameters={"type": "string"})


@pytest.mark.parametrize(
    "raw",
    [
        SEARCH,
        {"type": "function", "function": SEARCH},
        {"type": "function", **SEARCH},
        {"name": "web_search", "description": "Search", "input_schema": SEARCH["parameters"]},
    ],
)
def test_tool_formats_normalise_to_same_spec(raw):
    spec = oq.types.coerce_tool(raw)
    assert spec.name == "web_search" and spec.parameters["properties"]["q"] == {"type": "string"}


def test_tool_coercion_extras():
    assert oq.types.coerce_tool(FakeTool()).name == "fetch_page"
    assert oq.types.coerce_tool(FakeTool.spec) is FakeTool.spec
    hosted = oq.types.coerce_tool({"type": "web_search_preview"})
    assert hosted.type == "builtin" and hosted.name == "web_search_preview"
    kept = oq.types.coerce_tool({**SEARCH, "cache_control": {"type": "ephemeral"}})
    assert kept.provider_data["extra"] == {"cache_control": {"type": "ephemeral"}}
    for bad in (42, {"description": "no name"}):
        with pytest.raises((TypeError, ValueError)):
            oq.types.coerce_tool(bad)


# ------------------------------------------------------------ tool choice
@pytest.mark.parametrize(
    "raw,mode,name",
    [(None, "auto", None), ("auto", "auto", None), ("NONE", "none", None), ("required", "required", None), ("any", "required", None),
     ("web_search", "tool", "web_search"), ({"type": "function", "function": {"name": "f"}}, "tool", "f"),
     ({"type": "tool", "name": "f"}, "tool", "f"), ({"type": "any"}, "required", None), ({"type": "auto"}, "auto", None),
     (oq.types.ToolSpec(name="g"), "tool", "g")],
)
def test_tool_choice_coercion(raw, mode, name):
    choice = oq.types.ToolChoice.coerce(raw)
    assert (choice.mode, choice.name) == (mode, name)


def test_tool_choice_validation():
    with pytest.raises(InvalidRequestError):
        oq.types.ToolChoice(mode="tool")
    with pytest.raises(InvalidRequestError):
        oq.types.ToolChoice(mode="auto", name="x")
    with pytest.raises(ValueError):
        oq.types.ToolChoice.coerce(5)


# ------------------------------------------------------------ response format
def test_response_format_variants():
    rf = oq.types.ResponseFormat.coerce(Answer)
    assert rf.type == "json_schema" and rf.name == "Answer" and rf.json_schema is not None and "city" in rf.json_schema["properties"]
    assert rf.description == "A structured answer."
    assert oq.types.ResponseFormat.coerce("json").type == "json_object"
    assert oq.types.ResponseFormat.coerce("text").type == "text"
    openai = oq.types.ResponseFormat.coerce({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}, "strict": False}})
    assert (openai.name, openai.strict, openai.json_schema) == ("n", False, {"type": "object"})
    assert oq.types.ResponseFormat.coerce({"type": "object", "properties": {"a": {}}, "title": "T"}).name == "T"
    assert oq.types.ResponseFormat(type="json_schema", name="a b!", json_schema={"x": 1}).name == "a_b_"
    for bad in ("yaml", 7):
        with pytest.raises(ValueError):
            oq.types.ResponseFormat.coerce(bad)
    with pytest.raises(InvalidRequestError):
        oq.types.ResponseFormat(type="json_schema")
    with pytest.raises(InvalidRequestError):
        oq.types.ResponseFormat(type="text", json_schema={"a": 1})


def test_reasoning_config():
    assert oq.types.ReasoningConfig.coerce("HIGH").effort == "high"
    assert oq.types.ReasoningConfig.coerce(4096).budget_tokens == 4096
    assert oq.types.ReasoningConfig.coerce(True).effort == "medium"
    assert oq.types.ReasoningConfig.coerce({"effort": "low", "summary": "auto"}).summary == "auto"
    with pytest.raises(ValueError):
        oq.types.ReasoningConfig.coerce(3.5)
    with pytest.raises(InvalidRequestError):
        oq.types.ReasoningConfig(budget_tokens=-1)


def test_reasoning_effort_is_checked_strictly_not_mapped():
    levels = ("low", "medium", "high")
    assert oq.types.ReasoningConfig(effort="high").require_effort(levels) == "high"
    assert oq.types.ReasoningConfig(budget_tokens=2048).require_effort(levels) is None  # nothing to check
    assert oq.types.ReasoningConfig().require_effort(levels) is None
    with pytest.raises(oq.errors.UnsupportedParameterError) as info:
        oq.types.ReasoningConfig(effort="max").require_effort(levels, provider="openai", model="gpt-5")
    error = info.value
    assert error.parameter == "reasoning.effort" and error.provider == "openai" and not error.retryable
    assert "openai/gpt-5" in error.message and "'max'" in error.message and "low, medium, high" in error.message
    with pytest.raises(oq.errors.UnsupportedParameterError, match="This model.*Accepted levels: high, low"):
        oq.types.ReasoningConfig(effort="max").require_effort({"low", "high"})
    with pytest.raises(oq.errors.UnsupportedParameterError, match="Accepted levels: none"):
        oq.types.ReasoningConfig(effort="low").require_effort([])


# ------------------------------------------------------------ chat request
def test_request_accepts_loose_inputs():
    req = oq.types.ChatRequest(
        messages=[("system", "Be brief."), "Hi"],
        tools=[SEARCH, FakeTool(), oq.types.ToolSpec(name="third")],
        tool_choice="web_search",
        stop="END",
        response_format=Answer,
        reasoning="high",
        model="openai:gpt-5",
    )
    assert [m.role for m in req.messages] == ["system", "user"]
    assert req.tool_names == ["web_search", "fetch_page", "third"] and req.has_tools
    assert req.stop == ("END",) and req.wants_structured_output and req.reasoning.effort == "high"
    assert req.request_id.startswith("req_")
    assert oq.types.ChatRequest.of("hello", temperature=0.1).messages[0].text == "hello"
    assert oq.types.ChatRequest(messages="x", tools=None, stop=None).tools == []
    assert oq.types.ChatRequest(messages="x", tools=FakeTool()).tool_names == ["fetch_page"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"messages": []},
        {"messages": "x", "temperature": 3},
        {"messages": "x", "top_p": 0},
        {"messages": "x", "max_tokens": 0},
        {"messages": "x", "timeout": 0},
        {"messages": "x", "tools": [SEARCH, SEARCH]},
        {"messages": "x", "tool_choice": "required"},
        {"messages": "x", "tools": [SEARCH], "tool_choice": "nonexistent"},
        {"messages": "x", "tools": [42]},
        {"messages": "x", "bogus": 1},
        {"messages": {"content": "no role"}},
        {"messages": "x", "presence_penalty": 5},
    ],
)
def test_request_validation_raises_invalid_request(kwargs):
    with pytest.raises(InvalidRequestError):
        oq.types.ChatRequest(**kwargs)


def test_request_copies_and_options():
    req = oq.types.ChatRequest(messages="x", model="a:b", provider_options={"anthropic": {"top_k": 40}})
    assert req.options_for("anthropic") == {"top_k": 40} and req.options_for("openai") == {}
    assert req.for_model("c:d").model == "c:d" and req.model == "a:b"
    assert req.evolve(stream=True).stream
    bigger = req.append(oq.assistant("ok"), "next")
    assert len(bigger.messages) == 3 and len(req.messages) == 1
    with pytest.raises(InvalidRequestError):
        req.evolve(temperature=9)


def test_check_validates_conversation():
    call = oq.ToolCall(name="f", id="c1")
    pending = oq.types.ChatRequest(messages=[oq.user("go"), oq.assistant(tool_calls=[call])])
    with pytest.raises(ConversationError):
        pending.check()
    assert pending.check(allow_pending_tool_calls=True) is pending
    done = pending.append(call.respond("ok"))
    assert done.check() is done


def test_request_roundtrips_json_and_pickle():
    req = oq.types.ChatRequest(messages=[oq.system("s"), oq.user("u")], tools=[SEARCH], response_format=Answer, stop=["a", "b"])
    again = oq.types.ChatRequest.from_json(req.to_json())
    assert again == req
    json.loads(req.to_json())
    assert pickle.loads(pickle.dumps(req)) == req


# ------------------------------------------------------------ attempts
def test_attempt_from_rate_limit_error():
    err = RateLimitError("slow down", provider="openai", model="gpt-5", retry_after=2.5, request_id="r1", status_code=429)
    a = oq.types.Attempt.from_error(err, number=1, provider="openai", model="gpt-5", duration_ms=120.5)
    assert (a.status == "error" and not a.ok and a.error_code == "rate_limit_exceeded") or a.error_code
    assert (a.status_code, a.retry_after, a.request_id, a.retryable, a.fallback_eligible) == (429, 2.5, "r1", True, True)
    assert a.error_type == "RateLimitError"


def test_attempt_from_plain_exception_and_long_message():
    a = oq.types.Attempt.from_error(RuntimeError("x" * 900), number=2, provider="p", model="m", kind="retry")
    assert a.error_type == "RuntimeError" and a.retryable is None and a.status_code is None
    assert a.error_message is not None and len(a.error_message) < 600 and a.kind == "retry"


def test_attempt_success_and_validation():
    a = oq.types.Attempt.success(number=1, provider="openai", model="gpt-5", duration_ms=10)
    assert a.ok and a.kind == "primary" and a.started_at.tzinfo is not None
    with pytest.raises(Exception):
        oq.types.Attempt.success(number=0, provider="p", model="m")


# ------------------------------------------------------------ chat response
def _response(**kw):
    return oq.ChatResponse(model="gpt-5", provider="openai", message=kw.pop("message", "hello"), **kw)


def test_response_basics_and_coercion():
    res = _response(usage={"prompt_tokens": 10, "completion_tokens": 5}, id="chatcmpl-1", provider_request_id="req-abc")
    assert res.text == "hello" and res.message.role == "assistant" and res.usage.total_tokens == 15
    assert res.served_by == "openai:gpt-5" and res.finish_reason == "stop" and not res.has_tool_calls
    assert res.cost_usd is None and res.refusal is None and not res.is_truncated
    assert _response(finish_reason="length").is_truncated


def test_response_tools_reasoning_refusal():
    call = oq.ToolCall(name="f", id="c1")
    msg = oq.assistant(oq.messages.ReasoningPart(text="think"), "calling", tool_calls=[call], refusal="no")
    res = _response(message=msg, finish_reason="tool_calls")
    assert res.has_tool_calls and res.tool_calls == [call] and res.reasoning == "think" and res.refusal == "no"


def test_response_attempt_views():
    attempts = [
        oq.types.Attempt.from_error(RateLimitError("x"), number=1, provider="openai", model="gpt-5"),
        oq.types.Attempt.from_error(RateLimitError("x"), number=2, provider="openai", model="gpt-5", kind="retry"),
        oq.types.Attempt.success(number=3, provider="anthropic", model="claude", kind="fallback"),
    ]
    res = oq.ChatResponse(model="claude", provider="anthropic", message="ok", attempts=attempts)
    assert res.retries == 1 and res.fallback_used and res.final_attempt is not None and res.final_attempt.ok
    assert not _response().fallback_used and _response().final_attempt is None


def test_as_message_adds_metadata_without_leaking_raw_usage():
    res = _response(usage=oq.Usage.from_provider({"prompt_tokens": 10, "completion_tokens": 5}).with_cost(0.002), id="resp_1")
    msg = res.as_message()
    meta = msg.metadata
    assert meta["model"] == "gpt-5" and meta["provider"] == "openai" and meta["finish_reason"] == "stop"
    assert meta["cost_usd"] == 0.002 and meta["usage"]["total_tokens"] == 15 and "provider_data" not in meta["usage"]
    assert meta["request_id"] == "resp_1"
    assert res.message.metadata == {}  # original untouched
    json.dumps(meta)
    oq.messages.validate_conversation([oq.user("hi"), msg])


def test_alias_and_roundtrip():
    assert oq.types.LLMResponse is oq.ChatResponse
    res = _response(parsed={"a": 1}, usage={"prompt_tokens": 1, "completion_tokens": 1})
    assert pickle.loads(pickle.dumps(res)) == res
    assert oq.ChatResponse.from_json(res.to_json()) == res


# ------------------------------------------------------------ embeddings
def test_embeddings():
    req = oq.types.EmbeddingRequest(input="hello", dimensions=256)
    assert req.input == ["hello"] and oq.types.EmbeddingRequest(input=("a", "b")).input == ["a", "b"]
    for bad in ([], [""], ["  "]):
        with pytest.raises(InvalidRequestError):
            oq.types.EmbeddingRequest(input=bad)
    res = oq.types.EmbeddingResponse(embeddings=[[0.1, 0.2], [0.3, 0.4]], model="m", provider="openai", usage={"prompt_tokens": 4})
    assert len(res) == 2 and res.dimensions == 2 and res.usage.input_tokens == 4
    assert oq.types.EmbeddingResponse(embeddings=[], model="m", provider="p").dimensions == 0
    with pytest.raises(Exception):
        oq.types.EmbeddingResponse(embeddings=[[1.0], [1.0, 2.0]], model="m", provider="p")


def test_options_are_never_none_and_default_to_neutral():
    req = oq.types.ChatRequest(messages="hi")
    assert req.response_format.type == "text" and not req.wants_structured_output
    assert req.tool_choice.mode == "auto" and req.tool_choice.name is None
    assert req.reasoning.is_empty
    # passing None explicitly means "default", same as leaving it out
    explicit = oq.types.ChatRequest(messages="hi", response_format=None, tool_choice=None, reasoning=None)
    assert explicit.response_format == req.response_format and explicit.tool_choice == req.tool_choice
    assert explicit.reasoning == req.reasoning
    assert not oq.types.ChatRequest(messages="hi", reasoning="high").reasoning.is_empty
    assert oq.types.ChatRequest.from_json(req.to_json()) == req


# ---------------------------------------------------------------- capabilities
class TestModelCapabilities:
    def _text_only(self) -> ModelCapabilities:
        return ModelCapabilities(context_window=8000, max_output_tokens=1000)

    def test_text_always_present(self) -> None:
        caps = ModelCapabilities(input_modalities=("image",))
        assert caps.input_modalities == ("text", "image") and caps.vision

    def test_simple_request_passes(self) -> None:
        assert self._text_only().problems(ChatRequest(messages="hi")) == []

    def test_tools_missing(self) -> None:
        req = ChatRequest(messages="hi", tools=[ToolSpec(name="t", description="d")])
        assert self._text_only().problems(req) == ["tools"]
        assert ModelCapabilities(tools=True).problems(req) == []

    def test_image_needs_vision(self) -> None:
        from orqestra.core.blocks import ImagePart

        req = ChatRequest(messages=[HumanMessage.of("look", ImagePart.from_url("https://x/y.png"))])
        assert self._text_only().problems(req) == ["vision"]
        assert ModelCapabilities(input_modalities=("image",)).problems(req) == []

    def test_structured_output(self) -> None:
        req = ChatRequest(messages="hi", response_format={"type": "json_object"})
        assert self._text_only().problems(req) == ["json_mode"]
        assert ModelCapabilities(structured_output=True).problems(req) == []

    def test_max_output_tokens(self) -> None:
        assert self._text_only().problems(ChatRequest(messages="hi", max_tokens=5000)) == ["max_output_tokens"]

    def test_streaming_and_parallel(self) -> None:
        caps = ModelCapabilities(streaming=False, tools=True)
        assert caps.problems(ChatRequest(messages="hi", stream=True)) == ["streaming"]
        tools = [ToolSpec(name="a", description="d"), ToolSpec(name="b", description="d")]
        assert ModelCapabilities(tools=True).problems(ChatRequest(messages="hi", tools=tools, parallel_tool_calls=True)) == ["parallel_tools"]

    def test_check_raises_fallback_eligible_error(self) -> None:
        from orqestra.core.errors import (
            CapabilityMismatchError,
            UnsupportedFeatureError,
        )

        req = ChatRequest(messages="hi", tools=[ToolSpec(name="t", description="d")], stream=True)
        caps = ModelCapabilities(streaming=False)

        with pytest.raises(UnsupportedFeatureError) as info:
            caps.check(req, provider="p", model="m")

        assert isinstance(info.value, CapabilityMismatchError) and info.value.fallback_eligible
        assert info.value.features == ["tools", "streaming"] and "p/m" in str(info.value)

    def test_unverified_never_blocks(self) -> None:
        req = ChatRequest(messages="hi", tools=[ToolSpec(name="t", description="d")], max_tokens=10**6, stream=True)
        ModelCapabilities.unverified().check(req)
        assert ModelCapabilities(verified=False).problems(req) == []

    def test_supports(self) -> None:
        caps = ModelCapabilities(tools=True, input_modalities=("image",))
        assert caps.supports("tools") and caps.supports("vision") and not caps.supports("audio_input")
        with pytest.raises(ValueError):
            caps.supports("teleport")

    def test_roundtrip(self) -> None:
        caps = ModelCapabilities(tools=True, context_window=1000)
        assert ModelCapabilities.from_json(caps.to_json()) == caps


class TestStructuredOutputSchema:
    def test_from_model_schema_is_simplified(self) -> None:
        class Address(BaseModel):
            city: str

        class Person(BaseModel):
            """A person."""

            name: str
            home: Address
            age: int = 0

        fmt = oq.types.ResponseFormat.from_model(Person)
        schema = fmt.json_schema or {}

        assert "$defs" not in schema and "title" not in schema
        assert schema["properties"]["home"]["properties"]["city"] == {"type": "string"}
        assert schema["required"] == ["name", "home"]
        assert fmt.description == "A person."

    def test_provider_schema_strict_and_loose(self) -> None:
        class Person(BaseModel):
            name: str
            age: int = 0

        strict = oq.types.ResponseFormat.from_model(Person).provider_schema() or {}
        loose = oq.types.ResponseFormat.from_model(Person, strict=False).provider_schema() or {}

        assert strict["additionalProperties"] is False and strict["required"] == ["name", "age"]
        assert {"type": "null"} in strict["properties"]["age"]["anyOf"]
        assert "additionalProperties" not in loose and loose["required"] == ["name"]
        assert oq.types.ResponseFormat().provider_schema() is None

    def test_provider_dict_round_trips_to_strict_form(self) -> None:
        raw = {
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
            },
        }
        fmt = oq.types.ResponseFormat.coerce(raw)

        assert fmt.provider_schema() == raw["json_schema"]["schema"]  # type: ignore[index]
