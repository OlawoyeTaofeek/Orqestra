# tests/unit/llm/providers/test_openai_responses.py
"""The OpenAI Responses adapter, offline: the exact JSON sent, replies parsed, the stream, reasoning replay and errors.

``httpx2.MockTransport`` stands in for api.openai.com, so every test shows what goes over the wire.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from orqestra.core.blocks import (
    DocumentPart,
    ImagePart,
    ProviderPart,
    ReasoningPart,
    TextPart,
    ToolCall,
)
from orqestra.core.context import FakeClock
from orqestra.core.errors import (
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
    StreamInterruptedError,
    UnsupportedFeatureError,
    UnsupportedMediaError,
    UnsupportedParameterError,
)
from orqestra.core.events import (
    EventBus,
    ReasoningDelta,
    RefusalDelta,
    StreamEnd,
    TextDelta,
    ToolCallDelta,
    ToolCallStart,
)
from orqestra.core.messages import (
    AIMessage,
    ToolMessage,
    assistant,
    developer,
    system,
    user,
)
from orqestra.core.settings import Settings
from orqestra.core.types import ChatRequest, ResponseFormat
from orqestra.llm import LLM, Model
from orqestra.llm.providers.openai.responses_translate import build_request
from orqestra.providers import OpenAIChatProvider, OpenAIResponsesProvider, get_provider_factory
from orqestra.routing import Retry

Handler = Callable[[httpx2.Request], httpx2.Response]

MODEL = "gpt-5.5"
PLAIN = "gpt-4o-mini"
WEATHER: dict[str, Any] = {
    "name": "get_weather",
    "description": "Weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


# =============================================================================
# helpers
# =============================================================================
def message_item(text: str, **extra: Any) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
        **extra,
    }


def response_body(
    *output: dict[str, Any], status: str = "completed", model: str = MODEL, **extra: Any
) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "status": status,
        "model": model,
        "output": list(output) or [message_item("ok")],
        "usage": {
            "input_tokens": 12,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 17,
        },
        **extra,
    }


class Wire:
    """Records requests and answers from a list of JSON bodies (the last repeats)."""

    def __init__(
        self,
        *bodies: dict[str, Any],
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.bodies = list(bodies) or [response_body()]
        self.status = status
        self.reply_headers = headers or {"x-request-id": "req_123"}
        self.seen: list[dict[str, Any]] = []
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.seen.append(json.loads(request.content))
        index = min(len(self.seen) - 1, len(self.bodies) - 1)

        return httpx2.Response(
            self.status, json=self.bodies[index], headers=self.reply_headers
        )

    @property
    def last(self) -> dict[str, Any]:
        return self.seen[-1]


def llm_for(handler: Handler, model: str = MODEL, **options: Any) -> LLM:
    provider = OpenAIResponsesProvider(
        api_key="sk-test", transport=httpx2.MockTransport(handler)
    )

    return LLM(
        models=Model(f"openai:{model}", **options),
        settings=Settings(),
        providers={"openai": provider},
        bus=EventBus(),
        clock=FakeClock(),
        retry=Retry(max_attempts=1),
    )


def wire_of(*messages: Any, model: str = MODEL, **kw: Any) -> dict[str, Any]:
    """The body ``build_request`` makes (no network)."""
    efforts = kw.pop("efforts", None)
    reasoning_model = kw.pop("reasoning_model", None)

    return build_request(
        ChatRequest(messages=list(messages), model=model, **kw),
        model=model,
        efforts=efforts,
        reasoning_model=reasoning_model,
        stream=False,
    )


def sse(*events: dict[str, Any]) -> str:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def stream_events(text: str) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            text=text,
            headers={"content-type": "text/event-stream", "x-request-id": "req_s"},
        )

    return handler


CREATED = {
    "type": "response.created",
    "response": {"id": "resp_s", "model": MODEL, "status": "in_progress"},
}


def completed(**extra: Any) -> dict[str, Any]:
    usage = {
        "input_tokens": 20,
        "output_tokens": 9,
        "output_tokens_details": {"reasoning_tokens": 0},
    }

    return {
        "type": "response.completed",
        "response": {"id": "resp_s", "status": "completed", "usage": usage, **extra},
    }


def text_delta(text: str, index: int = 0) -> dict[str, Any]:
    return {
        "type": "response.output_text.delta",
        "output_index": index,
        "content_index": 0,
        "delta": text,
    }


# =============================================================================
# routing: which class "openai" means
# =============================================================================
def test_openai_is_responses_on_openai_and_chat_on_a_custom_server() -> None:
    factory = get_provider_factory("openai")

    assert isinstance(factory(api_key="k"), OpenAIResponsesProvider)
    assert isinstance(
        factory(api_key="k", base_url="https://api.openai.com/v1"),
        OpenAIResponsesProvider,
    )
    assert isinstance(
        factory(api_key="k", base_url="http://gpu:8000/v1"), OpenAIChatProvider
    )
    assert get_provider_factory("openai_chat") is OpenAIChatProvider
    assert get_provider_factory("openai_responses") is OpenAIResponsesProvider


def test_request_goes_to_responses_with_a_bearer_key() -> None:
    wire = Wire()
    llm_for(wire).chat("hi")
    request = wire.requests[0]

    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == "Bearer sk-test"


# =============================================================================
# request
# =============================================================================
def test_instructions_input_and_nothing_stored() -> None:
    body = wire_of(
        system("Be brief."),
        developer("No emoji."),
        user("a"),
        assistant("b"),
        user("c"),
    )

    assert body["instructions"] == "Be brief.\n\nNo emoji."
    assert body["store"] is False
    assert body["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "a"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "b"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "c"}]},
    ]


def test_store_can_be_turned_on() -> None:
    body = wire_of(
        user("x"), provider_options={"openai": {"store": True}}, reasoning_model=True
    )

    assert body["store"] is True
    assert "include" not in body


def test_sampling_and_limit_names() -> None:
    body = wire_of(
        user("x"), model=PLAIN, temperature=0.3, top_p=0.9, max_tokens=200, user="u1"
    )

    assert (
        body["temperature"],
        body["top_p"],
        body["max_output_tokens"],
        body["user"],
    ) == (0.3, 0.9, 200, "u1")


@pytest.mark.parametrize(
    "field",
    [
        {"stop": ["x"]},
        {"seed": 1},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.5},
        {"top_k": 5},
    ],
)
def test_parameters_the_responses_api_lacks_are_refused(field: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedParameterError, match="openai_chat"):
        wire_of(user("x"), **field)


def test_images_and_documents() -> None:
    inline = ImagePart(source_type="base64", data="aGk=", media_type="image/png")
    remote = ImagePart.from_url("https://x.test/a.jpg", detail="high")
    pdf = DocumentPart(
        source_type="base64",
        data="JVBERi0=",
        media_type="application/pdf",
        filename="a.pdf",
    )
    link = DocumentPart(
        source_type="url", data="https://x.test/a.pdf", media_type="application/pdf"
    )
    note = DocumentPart(source_type="text", data="plain note")
    parts = wire_of(user(["look", inline, remote, pdf, link, note]))["input"][0][
        "content"
    ]

    assert parts[1] == {
        "type": "input_image",
        "image_url": "data:image/png;base64,aGk=",
    }
    assert parts[2] == {
        "type": "input_image",
        "image_url": "https://x.test/a.jpg",
        "detail": "high",
    }
    assert parts[3] == {
        "type": "input_file",
        "file_data": "data:application/pdf;base64,JVBERi0=",
        "filename": "a.pdf",
    }
    assert parts[4] == {"type": "input_file", "file_url": "https://x.test/a.pdf"}
    assert parts[5] == {"type": "input_text", "text": "plain note"}


def test_audio_is_refused_with_a_way_out() -> None:
    from orqestra.core.blocks import AudioPart

    audio = AudioPart(source_type="base64", data="aGk=", media_type="audio/mpeg")

    with pytest.raises(UnsupportedMediaError, match="openai_chat"):
        wire_of(user(["listen", audio]))


def test_tools_are_flat_and_choices_map() -> None:
    body = wire_of(user("w"), tools=[WEATHER])

    assert body["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Weather for a city.",
            "parameters": WEATHER["parameters"],
            "strict": False,
        }
    ]
    assert body["tool_choice"] == "auto"
    assert (
        wire_of(user("w"), tools=[WEATHER], tool_choice="required")["tool_choice"]
        == "required"
    )
    assert wire_of(user("w"), tools=[WEATHER], tool_choice="get_weather")[
        "tool_choice"
    ] == {
        "type": "function",
        "name": "get_weather",
    }
    assert (
        wire_of(user("w"), tools=[WEATHER], parallel_tool_calls=False)[
            "parallel_tool_calls"
        ]
        is False
    )


def test_strict_tool_is_sent_strict() -> None:
    body = wire_of(user("w"), tools=[{**WEATHER, "strict": True}])

    assert body["tools"][0]["strict"] is True


def test_tool_loop_items() -> None:
    call = ToolCall(id="call_1", name="get_weather", arguments={"city": "Lagos"})
    body = wire_of(
        user("w?"),
        AIMessage("", tool_calls=[call]),
        ToolMessage('{"temp": 31}', tool_call_id="call_1"),
    )

    assert body["input"][1] == {
        "type": "function_call",
        "call_id": "call_1",
        "name": "get_weather",
        "arguments": '{"city": "Lagos"}',
    }
    assert body["input"][2] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": '{"temp": 31}',
    }


def test_json_schema_and_json_mode_go_in_text_format() -> None:
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
    }
    body = wire_of(
        user("x"),
        response_format=ResponseFormat(
            type="json_schema", json_schema=schema, name="Num"
        ),
    )
    fmt = body["text"]["format"]

    assert fmt["type"] == "json_schema" and fmt["name"] == "Num"
    assert fmt["schema"]["properties"] == {"n": {"type": "integer"}}
    assert wire_of(user("x"), response_format="json")["text"] == {
        "format": {"type": "json_object"}
    }


def test_regex_is_refused_with_the_feature_named() -> None:
    with pytest.raises(UnsupportedFeatureError) as info:
        wire_of(user("x"), response_format=ResponseFormat.regex("(a|b)"))

    assert "regex_output" in info.value.features


def test_provider_options_merge_and_tools_are_added() -> None:
    body = wire_of(
        user("news"),
        tools=[WEATHER],
        provider_options={
            "openai": {
                "tools": [{"type": "web_search"}],
                "text": {"verbosity": "low"},
                "service_tier": "flex",
            }
        },
    )

    assert body["tools"][1] == {"type": "web_search"}
    assert body["text"] == {"verbosity": "low"}
    assert body["service_tier"] == "flex"


# =============================================================================
# reasoning
# =============================================================================
def test_effort_summary_and_encrypted_content() -> None:
    body = wire_of(
        user("x"),
        reasoning={"effort": "low", "include_thoughts": True},
        reasoning_model=True,
    )

    assert body["reasoning"] == {"effort": "low", "summary": "auto"}
    assert body["include"] == ["reasoning.encrypted_content"]


def test_no_encrypted_content_is_requested_for_a_plain_model() -> None:
    assert "include" not in wire_of(user("x"), model=PLAIN, reasoning_model=False)


def test_off_maps_to_none_where_the_model_has_it() -> None:
    efforts = ("none", "low", "medium", "high")

    assert wire_of(user("x"), reasoning="off", efforts=efforts)["reasoning"] == {
        "effort": "none"
    }

    with pytest.raises(UnsupportedParameterError, match="none"):
        wire_of(user("x"), reasoning="off", efforts=("low", "medium", "high"))


def test_an_effort_the_model_lacks_is_refused_with_the_list() -> None:
    with pytest.raises(UnsupportedParameterError, match="low, medium, high"):
        wire_of(user("x"), reasoning="xhigh", efforts=("low", "medium", "high"))


def test_token_budget_is_refused() -> None:
    with pytest.raises(UnsupportedParameterError, match="level"):
        wire_of(user("x"), reasoning=2048)


def test_reasoning_item_is_replayed_and_foreign_reasoning_dropped() -> None:
    call = ToolCall(id="call_1", name="get_weather", arguments={})
    message = AIMessage(
        [
            ReasoningPart(text="because", signature="rs_1", data="ENC"),
            ReasoningPart(text="claude thinking", signature="anthropic-sig"),
            ReasoningPart(text="gemini", signature="g-sig"),
        ],
        tool_calls=[call],
    )
    items = wire_of(user("w"), message, ToolMessage("ok", tool_call_id="call_1"))[
        "input"
    ]

    assert items[1] == {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "because"}],
        "encrypted_content": "ENC",
    }
    assert items[2]["type"] == "function_call"
    assert len([i for i in items if i.get("type") == "reasoning"]) == 1


def test_hosted_tool_items_are_echoed() -> None:
    item = {"type": "web_search_call", "id": "ws_1", "status": "completed"}
    message = AIMessage(
        [
            ProviderPart(provider="openai", kind="web_search_call", data=item),
            TextPart(text="found"),
        ]
    )

    assert wire_of(user("x"), message)["input"][1:] == [
        item,
        {"role": "assistant", "content": [{"type": "output_text", "text": "found"}]},
    ]


# =============================================================================
# response
# =============================================================================
def test_text_reply_usage_and_ids() -> None:
    wire = Wire(
        response_body(
            message_item("Hello"),
            usage={
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens": 9,
                "output_tokens_details": {"reasoning_tokens": 6},
            },
        )
    )
    response = llm_for(wire).chat("hi")

    assert response.text == "Hello"
    assert response.finish_reason == "stop"
    assert response.provider == "openai" and response.model == MODEL
    assert response.provider_request_id == "req_123"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (10, 9)
    assert (response.usage.cached_input_tokens, response.usage.reasoning_tokens) == (
        4,
        6,
    )
    assert response.usage.cost_usd is not None


def test_reasoning_and_function_call_round_trip() -> None:
    wire = Wire(
        response_body(
            {
                "type": "reasoning",
                "id": "rs_9",
                "summary": [{"type": "summary_text", "text": "need weather"}],
                "encrypted_content": "ENC9",
            },
            {
                "type": "function_call",
                "id": "fc_9",
                "call_id": "call_9",
                "name": "get_weather",
                "arguments": '{"city": "Lagos"}',
                "status": "completed",
            },
        ),
        response_body(message_item("31C")),
    )
    llm = llm_for(wire)
    first = llm.chat("weather?", tools=[WEATHER], reasoning="low")

    assert first.finish_reason == "tool_calls"
    assert first.tool_calls[0].id == "call_9" and first.tool_calls[0].arguments == {
        "city": "Lagos"
    }

    second = llm.chat(
        [
            user("weather?"),
            first.message,
            ToolMessage('{"temp": 31}', tool_call_id="call_9"),
        ],
        tools=[WEATHER],
        reasoning="low",
    )
    items = wire.last["input"]

    assert (
        items[1]["type"] == "reasoning"
        and items[1]["id"] == "rs_9"
        and items[1]["encrypted_content"] == "ENC9"
    )
    assert items[2] == {
        "type": "function_call",
        "call_id": "call_9",
        "name": "get_weather",
        "arguments": '{"city": "Lagos"}',
    }
    assert items[3] == {
        "type": "function_call_output",
        "call_id": "call_9",
        "output": '{"temp": 31}',
    }
    assert second.text == "31C"


def test_citations_from_web_search() -> None:
    item = message_item("Lagos is big.")
    item["content"][0]["annotations"] = [
        {
            "type": "url_citation",
            "url": "https://a.test",
            "title": "A",
            "start_index": 0,
            "end_index": 5,
        }
    ]
    response = llm_for(Wire(response_body(item))).chat("x")
    text = next(p for p in response.message.parts if isinstance(p, TextPart))

    assert (
        text.citations[0].url,
        text.citations[0].title,
        text.citations[0].end_index,
    ) == ("https://a.test", "A", 5)


def test_hosted_tool_call_survives_as_provider_part() -> None:
    item = {"type": "web_search_call", "id": "ws_1", "status": "completed"}
    response = llm_for(Wire(response_body(item, message_item("done")))).chat("x")
    kept = [p for p in response.message.parts if p.type == "provider"]

    assert kept and kept[0].data == item


def test_incomplete_and_filtered_finish_reasons() -> None:
    cut = response_body(
        message_item("cut"),
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    blocked = response_body(
        message_item("no"),
        status="incomplete",
        incomplete_details={"reason": "content_filter"},
    )

    assert llm_for(Wire(cut)).chat("x").finish_reason == "length"
    assert llm_for(Wire(blocked)).chat("x").finish_reason == "content_filter"


def test_a_max_tokens_cut_before_any_text_is_still_a_length_finish() -> None:
    empty = response_body(
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "E"},
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    response = llm_for(Wire(empty)).chat("x")

    assert response.finish_reason == "length" and response.text == ""


def test_refusal_is_structured() -> None:
    item = {
        "type": "message",
        "id": "m",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": "I can't help with that."}],
    }
    response = llm_for(Wire(response_body(item))).chat("x")

    assert response.finish_reason == "refusal"
    assert (
        response.message.refusal is not None
        and response.message.refusal.reason == "I can't help with that."
    )


def test_failed_response_raises_a_typed_error() -> None:
    body = response_body(
        status="failed", error={"code": "rate_limit_exceeded", "message": "slow down"}
    )

    with pytest.raises(RateLimitError):
        llm_for(Wire(body)).chat("x")


def test_a_reply_without_output_is_invalid() -> None:
    from orqestra.core.errors import InvalidResponseError

    with pytest.raises(InvalidResponseError):
        llm_for(Wire({"id": "r", "status": "completed"})).chat("x")


# =============================================================================
# streaming
# =============================================================================
def test_text_stream() -> None:
    text = sse(
        CREATED, text_delta("Hel"), text_delta("lo"), text_delta(" there"), completed()
    )
    stream = llm_for(stream_events(text)).stream("hi")
    events = list(stream)

    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello there"
    assert stream.response.text == "Hello there"
    assert stream.response.finish_reason == "stop"
    assert (
        stream.response.usage.input_tokens,
        stream.response.usage.output_tokens,
    ) == (20, 9)
    assert isinstance(events[-1], StreamEnd)


def test_the_request_asks_for_a_stream() -> None:
    wire = Wire()

    def handler(request: httpx2.Request) -> httpx2.Response:
        wire(request)

        return httpx2.Response(200, text=sse(CREATED, text_delta("x"), completed()))

    list(llm_for(handler).stream("hi"))

    assert wire.last["stream"] is True


def test_function_call_stream_uses_the_tool_counter_for_indexes() -> None:
    events = [
        CREATED,
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "message", "id": "m"},
        },
        text_delta("Okay", 0),
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "id": "fc",
                "call_id": "call_7",
                "name": "get_weather",
                "arguments": "",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "delta": '{"city":',
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "delta": ' "Accra"}',
        },
        completed(),
    ]
    stream = llm_for(stream_events(sse(*events))).stream("w", tools=[WEATHER])
    seen = list(stream)

    assert [(e.index, e.id, e.name) for e in seen if isinstance(e, ToolCallStart)] == [
        (0, "call_7", "get_weather")
    ]
    assert (
        "".join(e.arguments for e in seen if isinstance(e, ToolCallDelta))
        == '{"city": "Accra"}'
    )
    assert stream.response.finish_reason == "tool_calls"
    assert stream.response.tool_calls[0].arguments == {"city": "Accra"}
    assert stream.response.text == "Okay"


def test_reasoning_summary_and_encrypted_item_stream() -> None:
    events = [
        CREATED,
        {
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "summary_index": 0,
            "delta": "First.",
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "summary_index": 1,
            "delta": "Second.",
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "reasoning",
                "id": "rs_5",
                "summary": [],
                "encrypted_content": "ENC5",
            },
        },
        text_delta("Answer", 1),
        completed(),
    ]
    stream = llm_for(stream_events(sse(*events))).stream("q", reasoning="low")
    seen = list(stream)
    reasoning = [e for e in seen if isinstance(e, ReasoningDelta)]

    assert "".join(e.text for e in reasoning) == "First.\n\nSecond."
    assert reasoning[-1].signature == "rs_5" and reasoning[-1].data == "ENC5"

    part = next(
        p for p in stream.response.message.parts if isinstance(p, ReasoningPart)
    )

    assert part.signature == "rs_5" and part.data == "ENC5"
    assert wire_of(user("q"), stream.response.message)["input"][1]["id"] == "rs_5"


def test_refusal_stream() -> None:
    events = [
        CREATED,
        {"type": "response.refusal.delta", "output_index": 0, "delta": "No."},
        completed(),
    ]
    stream = llm_for(stream_events(sse(*events))).stream("x")
    seen = list(stream)

    assert [e.text for e in seen if isinstance(e, RefusalDelta)] == ["No."]
    assert stream.response.finish_reason == "refusal"


def test_incomplete_stream_reports_length() -> None:
    done = {
        "type": "response.incomplete",
        "response": {
            "id": "r",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 3, "output_tokens": 50},
        },
    }
    stream = llm_for(stream_events(sse(CREATED, text_delta("par"), done))).stream("x")
    list(stream)

    assert stream.response.finish_reason == "length"


def test_stream_without_a_terminal_event_is_interrupted() -> None:
    with pytest.raises(StreamInterruptedError) as info:
        list(llm_for(stream_events(sse(CREATED, text_delta("par")))).stream("hi"))

    assert info.value.partial_text == "par"


def test_error_event_after_output_is_an_interruption() -> None:
    events = [
        CREATED,
        text_delta("a"),
        {"type": "error", "code": "rate_limit_exceeded", "message": "slow"},
    ]

    with pytest.raises(StreamInterruptedError):
        list(llm_for(stream_events(sse(*events))).stream("hi"))


def test_response_failed_event_is_typed() -> None:
    failed = {
        "type": "response.failed",
        "response": {
            "id": "r",
            "status": "failed",
            "error": {"code": "server_error", "message": "boom"},
        },
    }

    with pytest.raises(StreamInterruptedError):
        list(llm_for(stream_events(sse(CREATED, text_delta("a"), failed))).stream("hi"))


# =============================================================================
# errors
# =============================================================================
@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, AuthenticationError), (429, RateLimitError), (400, InvalidRequestError)],
)
def test_http_errors_map_to_typed_errors(
    status: int, expected: type[Exception]
) -> None:
    body = {"error": {"message": "nope", "type": "invalid_request_error", "code": None}}

    with pytest.raises(expected):
        llm_for(Wire(body, status=status)).chat("x")
