# tests/unit/llm/providers/test_openai_style.py
"""Tests for the OpenAI-style adapter (providers/_base) and the provider packages built on it (HTTP is mocked; nothing touches the network)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

import httpx2
import pytest
from pydantic import BaseModel

from orqestra.core.blocks import ImagePart, TextPart
from orqestra.core.errors import (
    AuthenticationError,
    InvalidRequestError,
    InvalidResponseError,
    MissingCredentialsError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    StreamInterruptedError,
    UnsupportedParameterError,
)
from orqestra.core.events import (
    ReasoningDelta,
    StreamAccumulator,
    StreamEnd,
    TextDelta,
    ToolCallStart,
)
from orqestra.core.messages import (
    AIMessage,
    DeveloperMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from orqestra.core.types import ChatRequest, ToolSpec
from orqestra.llm import (
    GroqProvider,
    OllamaProvider,
    OpenAIChatProvider,
    OpenAIStyleProvider,
    TogetherProvider,
)

T = TypeVar("T")
Handler = Callable[[httpx2.Request], httpx2.Response]


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def provider(handler: Handler, cls: type[OpenAIStyleProvider] = OllamaProvider, **kw: Any) -> OpenAIStyleProvider:
    kw.setdefault("api_key", "k")

    return cls(transport=httpx2.MockTransport(handler), **kw)


def ok(message: dict[str, Any] | None = None, **extra: Any) -> Handler:
    body = {"id": "r1", "model": "m", "choices": [{"message": message or {"content": "hi"}, "finish_reason": "stop"}], **extra}

    return lambda request: httpx2.Response(200, json=body, headers={"x-request-id": "req-9"})


def capture() -> tuple[list[dict[str, Any]], Handler]:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append({"body": json.loads(request.content), "url": str(request.url), "headers": dict(request.headers)})

        return httpx2.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    return seen, handler


def sse(*chunks: Any) -> Handler:
    lines = [c if isinstance(c, str) else f"data: {json.dumps(c)}" for c in chunks]

    return lambda request: httpx2.Response(200, text="\n\n".join([*lines, "data: [DONE]"]) + "\n\n", headers={"content-type": "text/event-stream"})


def req(prompt: Any = "hi", **kw: Any) -> ChatRequest:
    return ChatRequest(messages=prompt, model="m", **kw)


# ---------------------------------------------------------------- credentials
def test_missing_key_is_reported_locally(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(MissingCredentialsError) as info:
        GroqProvider()

    assert info.value.env_var == "GROQ_API_KEY"


def test_key_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOGETHER_API_KEY", "from-env")

    assert TogetherProvider().api_key == "from-env"


def test_ollama_needs_no_key_and_sends_no_auth_header() -> None:
    seen, handler = capture()
    run(provider(handler, api_key=None).chat(req()))

    assert "authorization" not in seen[0]["headers"]
    assert seen[0]["url"] == "http://localhost:11434/v1/chat/completions"


def test_bearer_header_and_custom_base_url() -> None:
    seen, handler = capture()
    run(provider(handler, OpenAIStyleProvider, name="vllm", base_url="http://gpu:8000/v1/", api_key="sk-1").chat(req()))

    assert seen[0]["headers"]["authorization"] == "Bearer sk-1" and seen[0]["url"] == "http://gpu:8000/v1/chat/completions"


# -------------------------------------------------------------------- payload
def payload_of(request: ChatRequest, cls: type[OpenAIStyleProvider] = OllamaProvider) -> dict[str, Any]:
    return provider(ok(), cls).build_payload(request, stream=False)


def test_sampling_parameters_and_stop() -> None:
    body = payload_of(req(temperature=0.2, top_p=0.9, max_tokens=50, stop="END", seed=1, user="u1"))

    assert body["temperature"] == 0.2 and body["max_tokens"] == 50 and body["stop"] == ["END"] and body["seed"] == 1 and body["user"] == "u1"


def test_max_tokens_field_name_depends_on_provider() -> None:
    assert payload_of(req(max_tokens=5), OpenAIChatProvider)["max_completion_tokens"] == 5
    assert payload_of(req(max_tokens=5), GroqProvider)["max_completion_tokens"] == 5
    assert payload_of(req(max_tokens=5), TogetherProvider)["max_tokens"] == 5


def test_top_k_is_rejected_unless_supported() -> None:
    assert payload_of(req(top_k=5), TogetherProvider)["top_k"] == 5

    with pytest.raises(UnsupportedParameterError, match="top_k"):
        payload_of(req(top_k=5), OpenAIChatProvider)


def test_messages_roles_and_developer_role() -> None:
    messages = [SystemMessage("be brief"), DeveloperMessage("dev"), HumanMessage("hi")]
    openai = payload_of(req(messages), OpenAIChatProvider)["messages"]
    other = payload_of(req(messages), GroqProvider)["messages"]

    assert [m["role"] for m in openai] == ["system", "developer", "user"]
    assert [m["role"] for m in other] == ["system", "system", "user"]


def test_images_become_image_url_parts() -> None:
    message = HumanMessage([TextPart(text="what is this"), ImagePart.from_base64("aGVsbG8=", media_type="image/png"), ImagePart.from_url("https://x/y.png", detail="high")])
    content = payload_of(req([message]))["messages"][0]["content"]

    assert content[0] == {"type": "text", "text": "what is this"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64,aGVsbG8="
    assert content[2]["image_url"] == {"url": "https://x/y.png", "detail": "high"}


def test_documents_are_rejected_clearly() -> None:
    from orqestra.core.blocks import DocumentPart

    with pytest.raises(InvalidRequestError, match="document"):
        payload_of(req([HumanMessage([DocumentPart(source_type="url", data="https://x/a.pdf")])]))


def test_tool_conversation_round_trip() -> None:
    from orqestra.core.blocks import ToolCall

    call = ToolCall(id="call_1", name="get_weather", arguments={"city": "Lagos"})
    messages = [HumanMessage("weather?"), AIMessage("", tool_calls=[call]), ToolMessage("28C", tool_call_id="call_1")]
    sent = payload_of(req(messages))["messages"]

    assert sent[1]["content"] is None
    assert sent[1]["tool_calls"] == [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lagos"}'}}]
    assert sent[2] == {"role": "tool", "tool_call_id": "call_1", "content": "28C"}


def test_tools_and_tool_choice() -> None:
    spec = ToolSpec(name="lookup", description="d", parameters={"type": "object", "properties": {"q": {"type": "string"}}})
    body = payload_of(req(tools=[spec], tool_choice="lookup", parallel_tool_calls=False))

    assert body["tools"][0] == {"type": "function", "function": {"name": "lookup", "description": "d", "parameters": spec.parameters}}
    assert body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert body["parallel_tool_calls"] is False
    assert payload_of(req(tools=[spec]))["tool_choice"] == "auto"
    assert "tools" not in payload_of(req())


def test_response_format_json_object_and_schema() -> None:
    class Person(BaseModel):
        name: str
        age: int = 0

    assert payload_of(req(response_format="json"))["response_format"] == {"type": "json_object"}
    sent = payload_of(req(response_format=Person))["response_format"]

    assert sent["type"] == "json_schema" and sent["json_schema"]["name"] == "Person" and sent["json_schema"]["strict"] is True
    assert sent["json_schema"]["schema"]["additionalProperties"] is False
    assert sent["json_schema"]["schema"]["required"] == ["name", "age"]


def test_reasoning_effort_is_validated_per_provider() -> None:
    assert payload_of(req(reasoning="low"))["reasoning_effort"] == "low"
    assert payload_of(req(reasoning="none"), GroqProvider)["reasoning_effort"] == "none"

    with pytest.raises(UnsupportedParameterError, match="effort"):
        payload_of(req(reasoning="max"))

    with pytest.raises(UnsupportedParameterError, match="budget_tokens"):
        payload_of(req(reasoning=2048))


def test_provider_options_are_merged_last() -> None:
    body = payload_of(req(provider_options={"ollama": {"keep_alive": "5m", "temperature": 0}}, temperature=0.9))

    assert body["keep_alive"] == "5m" and body["temperature"] == 0


def test_stream_payload_asks_for_usage() -> None:
    body = provider(ok()).build_payload(req(), stream=True)

    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}


# ------------------------------------------------------------------- response
def test_plain_response() -> None:
    response = run(provider(ok(usage={"prompt_tokens": 7, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}})).chat(req()))

    assert response.text == "hi" and response.model == "m" and response.provider == "ollama"
    assert response.usage.input_tokens == 7 and response.usage.output_tokens == 3 and response.usage.cached_input_tokens == 2
    assert response.provider_request_id == "req-9" and response.finish_reason == "stop"


def test_tool_calls_in_response() -> None:
    message = {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}]}
    response = run(provider(ok(message)).chat(req()))

    assert response.tool_calls[0].name == "lookup" and response.tool_calls[0].arguments == {"q": "x"}
    assert response.finish_reason == "tool_calls"  # even though the server said "stop"


def test_malformed_tool_arguments_are_recorded_not_raised() -> None:
    message = {"content": None, "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": "{oops"}}]}
    call = run(provider(ok(message)).chat(req())).tool_calls[0]

    assert not call.arguments_valid and call.parse_error


def test_missing_tool_call_id_is_generated() -> None:
    message = {"content": "", "tool_calls": [{"function": {"name": "lookup", "arguments": "{}"}}]}

    assert run(provider(ok(message)).chat(req())).tool_calls[0].id


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_reasoning_text_is_captured(field: str) -> None:
    response = run(provider(ok({"content": "answer", field: "because"})).chat(req()))

    assert response.reasoning == "because" and response.text == "answer"


def test_refusal_and_finish_reasons() -> None:
    refused = run(provider(ok({"content": None, "refusal": "no"})).chat(req()))

    assert refused.refusal == "no" and refused.finish_reason == "refusal"

    body = {"choices": [{"message": {"content": "x"}, "finish_reason": "length"}]}
    assert run(provider(lambda r: httpx2.Response(200, json=body)).chat(req())).is_truncated


def test_list_content_is_flattened() -> None:
    assert run(provider(ok({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})).chat(req())).text == "ab"


def test_no_choices_is_an_invalid_response() -> None:
    with pytest.raises(InvalidResponseError):
        run(provider(lambda r: httpx2.Response(200, json={"choices": []})).chat(req()))


def test_non_json_body_is_an_invalid_response() -> None:
    with pytest.raises(InvalidResponseError, match="not JSON"):
        run(provider(lambda r: httpx2.Response(200, text="<html>gateway</html>")).chat(req()))


# --------------------------------------------------------------------- errors
def test_http_errors_map_to_orqestra_errors() -> None:
    def failing(status: int, **kw: Any) -> Handler:
        return lambda r: httpx2.Response(status, json={"error": {"message": "nope", "type": "x"}}, **kw)

    with pytest.raises(AuthenticationError):
        run(provider(failing(401)).chat(req()))

    with pytest.raises(ProviderServerError) as server:
        run(provider(failing(500)).chat(req()))

    assert server.value.retryable

    with pytest.raises(RateLimitError) as limited:
        run(provider(failing(429, headers={"retry-after": "7", "x-request-id": "rq"})).chat(req()))

    assert limited.value.retry_after == 7.0 and limited.value.retryable and limited.value.request_id == "rq"
    assert limited.value.provider == "ollama" and limited.value.model == "m"


def test_plain_text_error_body() -> None:
    with pytest.raises(AuthenticationError, match="bad key"):
        run(provider(lambda r: httpx2.Response(401, text="bad key")).chat(req()))


def test_network_failures_map_to_retryable_errors() -> None:
    def timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    def refused(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(ProviderTimeoutError) as slow:
        run(provider(timeout).chat(req()))

    assert slow.value.retryable

    with pytest.raises(Exception) as down:
        run(provider(refused).chat(req()))

    assert getattr(down.value, "retryable", False)


# ------------------------------------------------------------------ streaming
def collect(handler: Handler, request: ChatRequest | None = None) -> list[Any]:
    async def go() -> list[Any]:
        return [event async for event in provider(handler).stream(request or req())]

    return run(go())


def test_text_stream_folds_into_a_response() -> None:
    events = collect(
        sse(
            {"id": "s1", "model": "m", "choices": [{"delta": {"role": "assistant", "content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}},
        )
    )
    acc = StreamAccumulator()

    for event in events:
        acc.add(event)

    response = acc.to_response()

    assert events[0].type == "stream.start" and isinstance(events[-1], StreamEnd)
    assert response.text == "Hello" and response.usage.input_tokens == 4 and response.id == "s1"


def test_tool_call_fragments_are_assembled() -> None:
    events = collect(
        sse(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "lookup", "arguments": ""}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"q":'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "x"}'}}]}, "finish_reason": "tool_calls"}]},
        )
    )
    acc = StreamAccumulator()

    for event in events:
        acc.add(event)

    call = acc.to_response().tool_calls[0]

    assert sum(isinstance(e, ToolCallStart) for e in events) == 1 and call.arguments == {"q": "x"} and call.id == "c1"


def test_reasoning_deltas() -> None:
    events = collect(sse({"choices": [{"delta": {"reasoning": "hmm"}}]}, {"choices": [{"delta": {"content": "yes"}, "finish_reason": "stop"}]}))

    assert any(isinstance(e, ReasoningDelta) and e.text == "hmm" for e in events) and any(isinstance(e, TextDelta) for e in events)


def test_error_before_first_event_is_a_provider_error() -> None:
    with pytest.raises(RateLimitError):
        collect(lambda r: httpx2.Response(429, json={"error": {"message": "slow"}}))


def test_error_frame_after_start_is_a_stream_interruption() -> None:
    handler = sse({"choices": [{"delta": {"content": "par"}}]}, {"error": {"message": "overloaded", "type": "server_error"}})

    with pytest.raises(StreamInterruptedError) as info:
        collect(handler)

    assert info.value.partial_text == "par"


def test_a_stream_is_complete_with_either_done_or_a_finish_reason_and_broken_with_neither() -> None:
    def body(*, reason: str | None, done: bool) -> Handler:
        chunk = {"choices": [{"delta": {"content": "par"}, "finish_reason": reason}]}

        return lambda r: httpx2.Response(200, text=f"data: {json.dumps(chunk)}\n\n" + ("data: [DONE]\n\n" if done else ""))

    assert isinstance(collect(body(reason=None, done=True))[-1], StreamEnd)
    assert isinstance(collect(body(reason="stop", done=False))[-1], StreamEnd)

    with pytest.raises(StreamInterruptedError) as info:
        collect(body(reason=None, done=False))

    assert info.value.partial_text == "par"


def test_empty_stream_is_invalid() -> None:
    with pytest.raises(InvalidResponseError, match="empty stream"):
        collect(lambda r: httpx2.Response(200, text="data: [DONE]\n\n"))


def test_malformed_event_is_invalid() -> None:
    with pytest.raises(InvalidResponseError):
        collect(lambda r: httpx2.Response(200, text="data: {broken\n\n"))
