# tests/unit/llm/providers/test_anthropic.py
"""The Anthropic adapter, offline: the exact JSON sent, replies parsed, the stream, thinking rules, errors and prices.

``httpx2.MockTransport`` stands in for api.anthropic.com, so every test shows what goes over the wire.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from orqestra.catalog import ModelCatalog, get_catalog
from orqestra.core.blocks import (
    CacheControl,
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
    MissingCredentialsError,
    RateLimitError,
    ServiceUnavailableError,
    StreamInterruptedError,
    UnsupportedMediaError,
    UnsupportedParameterError,
)
from orqestra.core.events import (
    EventBus,
    ReasoningDelta,
    StreamEnd,
    TextDelta,
    ToolCallDelta,
    ToolCallStart,
)
from orqestra.core.messages import (
    AIMessage,
    assistant,
    developer,
    system,
    user,
)
from orqestra.core.settings import Settings
from orqestra.core.types import ChatRequest
from orqestra.llm import LLM, Model
from orqestra.llm.providers.anthropic import config
from orqestra.llm.providers.anthropic.translate import build_request, safe_id
from orqestra.providers import AnthropicProvider
from orqestra.routing import Retry

Handler = Callable[[httpx2.Request], httpx2.Response]

SONNET = "claude-sonnet-5-5"
HAIKU_45 = "claude-haiku-4-5"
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
def message_body(
    *content: dict[str, Any],
    stop_reason: str = "end_turn",
    model: str = SONNET,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": list(content) or [{"type": "text", "text": "ok"}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 5},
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
        self.bodies = list(bodies) or [message_body()]
        self.status = status
        self.reply_headers = headers or {"request-id": "req_123"}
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


def llm_for(handler: Handler, model: str = SONNET, **options: Any) -> LLM:
    provider = AnthropicProvider(
        api_key="sk-ant-test", transport=httpx2.MockTransport(handler)
    )

    return LLM(
        models=Model(f"anthropic:{model}", **options),
        settings=Settings(),
        providers={"anthropic": provider},
        bus=EventBus(),
        clock=FakeClock(),
        retry=Retry(max_attempts=1),
    )


def wire_of(*messages: Any, model: str = SONNET, **kw: Any) -> dict[str, Any]:
    """The body ``build_request`` makes (no network)."""
    return build_request(
        ChatRequest(messages=list(messages), model=model, **kw),
        model=model,
        stream=False,
    ).body


def catalog() -> ModelCatalog:
    found = get_catalog("anthropic")
    assert found is not None

    return found


def sse(*events: dict[str, Any]) -> str:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def stream_events(text: str, status: int = 200) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status,
            text=text,
            headers={"content-type": "text/event-stream", "request-id": "req_s"},
        )

    return handler


START = {
    "type": "message_start",
    "message": {
        "id": "msg_s",
        "model": SONNET,
        "content": [],
        "usage": {"input_tokens": 20, "output_tokens": 1},
    },
}
STOP = {"type": "message_stop"}


def text_stream(*pieces: str, stop_reason: str = "end_turn") -> str:
    events: list[dict[str, Any]] = [
        START,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ]
    events += [
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": p},
        }
        for p in pieces
    ]
    events += [
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": 9},
        },
        STOP,
    ]

    return sse(*events)


# =============================================================================
# 1. the connection
# =============================================================================
def test_headers_and_address() -> None:
    wire = Wire()
    llm_for(wire).chat("hi")
    request = wire.requests[0]

    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "sk-ant-test"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in request.headers
    assert "anthropic-beta" not in request.headers


def test_missing_key_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(MissingCredentialsError) as info:
        AnthropicProvider()

    assert "ANTHROPIC_API_KEY" in str(info.value)


def test_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")

    assert AnthropicProvider().api_key == "from-env"


# =============================================================================
# 2. the request body
# =============================================================================
def test_plain_chat_body() -> None:
    wire = Wire()
    r = llm_for(wire).chat("hi")

    assert wire.last == {
        "model": SONNET,
        "max_tokens": 16000,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    }
    assert r.text == "ok"
    assert r.provider == "anthropic"
    assert r.provider_request_id == "req_123"


def test_max_tokens_is_required_and_capped_by_the_model() -> None:
    assert wire_of(user("hi"))["max_tokens"] == 16000
    assert wire_of(user("hi"), max_tokens=50)["max_tokens"] == 50

    capped = build_request(
        ChatRequest(messages=[user("hi")], model="x"),
        model="x",
        max_output=4000,
        stream=False,
    )

    assert capped.body["max_tokens"] == 4000


def test_system_and_developer_become_the_system_field() -> None:
    body = wire_of(system("Be brief."), developer("Use metric units."), user("hi"))

    assert body["system"] == "Be brief.\n\nUse metric units."
    assert [m["role"] for m in body["messages"]] == ["user"]


def test_system_with_cache_control_is_sent_as_blocks() -> None:
    sys_message = system(
        [TextPart(text="Long rules", cache_control=CacheControl(ttl="1h"))]
    )
    body = wire_of(sys_message, user("hi"))

    assert body["system"] == [
        {
            "type": "text",
            "text": "Long rules",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]


def test_multi_turn_alternates_and_merges() -> None:
    body = wire_of(user("a"), assistant("b"), user("c"), user("d"))

    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert [b["text"] for b in body["messages"][2]["content"]] == ["c", "d"]


def test_blank_text_is_dropped() -> None:
    body = wire_of(user("a"), assistant("   "), user("b"))

    assert [m["role"] for m in body["messages"]] == ["user"]


def test_stop_user_and_unsupported_parameters() -> None:
    body = wire_of(user("hi"), stop=["END"], user="u-1")

    assert body["stop_sequences"] == ["END"]
    assert body["metadata"] == {"user_id": "u-1"}

    bad: dict[str, Any] = {"seed": 1, "presence_penalty": 0.5, "frequency_penalty": 0.5}

    for name, value in bad.items():
        with pytest.raises(UnsupportedParameterError) as info:
            wire_of(user("hi"), **{name: value})

        assert info.value.parameter == name


def test_sampling_is_refused_on_models_that_reject_it() -> None:
    with pytest.raises(UnsupportedParameterError, match="rejects temperature"):
        wire_of(user("hi"), temperature=0.2)

    assert wire_of(user("hi"), model=HAIKU_45, temperature=0.2)["temperature"] == 0.2

    with pytest.raises(UnsupportedParameterError, match="0 to 1"):
        wire_of(user("hi"), model=HAIKU_45, temperature=1.5)

    with pytest.raises(UnsupportedParameterError, match="not both"):
        wire_of(user("hi"), model=HAIKU_45, temperature=0.2, top_p=0.9)


def test_unknown_model_is_not_checked_locally() -> None:
    body = wire_of(user("hi"), model="claude-future-9", temperature=0.3, top_k=5)

    assert body["temperature"] == 0.3
    assert body["top_k"] == 5


def test_provider_options_merge_and_betas_become_a_header() -> None:
    wire = Wire()
    llm = llm_for(wire)
    llm.chat(
        "hi",
        provider_options={
            "anthropic": {
                "metadata": {"user_id": "z"},
                "betas": ["my-beta-1"],
                "service_tier": "auto",
            }
        },
    )

    assert wire.last["metadata"] == {"user_id": "z"}
    assert wire.last["service_tier"] == "auto"
    assert "betas" not in wire.last
    assert wire.requests[0].headers["anthropic-beta"] == "my-beta-1"


# =============================================================================
# 3. images, documents, caching
# =============================================================================
def test_image_sources() -> None:
    url = ImagePart.from_url("https://example.com/a.png")
    b64 = ImagePart.from_base64("aGVsbG8=", media_type="image/png")
    body = wire_of(user("look", url, b64))

    blocks = body["messages"][0]["content"]

    assert blocks[1] == {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/a.png"},
    }
    assert blocks[2] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="},
    }


def test_file_id_needs_the_files_beta_header() -> None:
    wire = build_request(
        ChatRequest(
            messages=[
                user("x", ImagePart.from_file_id("file_1", media_type="image/png"))
            ],
            model=SONNET,
        ),
        model=SONNET,
        stream=False,
    )

    assert wire.body["messages"][0]["content"][1]["source"] == {
        "type": "file",
        "file_id": "file_1",
    }
    assert wire.headers == {"anthropic-beta": config.BETA_FILES}


def test_documents() -> None:
    pdf = DocumentPart.from_bytes(b"%PDF-1.4", filename="r.pdf", title="Report")
    text = DocumentPart.from_text("notes", title="N", enable_citations=True)
    blocks = wire_of(user("read", pdf, text))["messages"][0]["content"]

    assert blocks[1]["source"] == {
        "type": "base64",
        "media_type": "application/pdf",
        "data": "JVBERi0xLjQ=",
    }
    assert blocks[1]["title"] == "Report"
    assert blocks[2]["source"] == {
        "type": "text",
        "media_type": "text/plain",
        "data": "notes",
    }
    assert blocks[2]["citations"] == {"enabled": True}

    with pytest.raises(UnsupportedMediaError):
        wire_of(
            user("x", DocumentPart.from_bytes(b"x", media_type="application/msword"))
        )


def test_cache_control_on_user_text() -> None:
    body = wire_of(user([TextPart(text="big context", cache_control=CacheControl())]))

    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}


# =============================================================================
# 4. tools
# =============================================================================
def test_tool_definition_and_choice() -> None:
    body = wire_of(user("w"), tools=[WEATHER])

    assert body["tools"] == [
        {
            "name": "get_weather",
            "description": "Weather for a city.",
            "input_schema": WEATHER["parameters"],
        }
    ]
    assert "tool_choice" not in body

    assert wire_of(user("w"), model=HAIKU_45, tools=[WEATHER], tool_choice="required")[
        "tool_choice"
    ] == {"type": "any"}
    assert wire_of(
        user("w"), model=HAIKU_45, tools=[WEATHER], tool_choice="get_weather"
    )["tool_choice"] == {"type": "tool", "name": "get_weather"}
    assert wire_of(user("w"), tools=[WEATHER], tool_choice="none")["tool_choice"] == {
        "type": "none"
    }
    assert wire_of(user("w"), tools=[WEATHER], parallel_tool_calls=False)[
        "tool_choice"
    ] == {"type": "auto", "disable_parallel_tool_use": True}


def test_forced_tool_choice_is_refused_where_the_api_rejects_it() -> None:
    with pytest.raises(UnsupportedParameterError, match="forced tool_choice"):
        wire_of(user("w"), tools=[WEATHER], tool_choice="required")


def test_tool_round_trip_on_the_wire() -> None:
    first = message_body(
        {"type": "text", "text": "Checking."},
        {
            "type": "tool_use",
            "id": "toolu_01",
            "name": "get_weather",
            "input": {"city": "Lagos"},
        },
        stop_reason="tool_use",
    )
    wire = Wire(first, message_body({"type": "text", "text": "31C and sunny."}))
    llm = llm_for(wire)
    history: list[Any] = [user("Weather in Lagos?")]
    reply = llm.chat(history, tools=[WEATHER])

    assert reply.finish_reason == "tool_calls"
    assert reply.tool_calls[0].arguments == {"city": "Lagos"}
    assert reply.tool_calls[0].id == "toolu_01"
    assert reply.text == "Checking."

    history.append(reply.as_message())
    history.append(reply.tool_calls[0].respond({"temp_c": 31}))
    final = llm.chat(history, tools=[WEATHER])

    assert final.text == "31C and sunny."
    messages = wire.last["messages"]

    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [
        {"type": "text", "text": "Checking."},
        {
            "type": "tool_use",
            "id": "toolu_01",
            "name": "get_weather",
            "input": {"city": "Lagos"},
        },
    ]
    assert messages[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_01", "content": '{"temp_c": 31}'}
    ]


def test_parallel_tool_results_share_one_user_message_and_errors_are_flagged() -> None:
    calls = [
        ToolCall(id="a", name="get_weather", arguments={"city": "A"}),
        ToolCall(id="b", name="get_weather", arguments={"city": "B"}),
    ]
    body = wire_of(
        user("both"),
        AIMessage("", tool_calls=calls),
        calls[0].respond("sunny"),
        calls[1].respond("boom", is_error=True),
        user("thanks"),
        tools=[WEATHER],
    )
    results = body["messages"][2]["content"]

    assert [b["type"] for b in results] == ["tool_result", "tool_result", "text"]
    assert results[1]["is_error"] is True
    assert "is_error" not in results[0]


def test_foreign_tool_call_ids_are_made_safe_consistently() -> None:
    call = ToolCall(id="call.1:abc", name="get_weather", arguments={})
    body = wire_of(user("x"), AIMessage("", tool_calls=[call]), call.respond("ok"), tools=[WEATHER])

    assert safe_id("call.1:abc") == "call_1_abc"
    assert body["messages"][1]["content"][0]["id"] == "call_1_abc"
    assert body["messages"][2]["content"][0]["tool_use_id"] == "call_1_abc"


def test_tool_history_becomes_text_when_the_request_offers_no_tools() -> None:
    """Anthropic refuses tool blocks without ``tools``: an agent handing over to one with no tools sends this."""
    calls = [
        ToolCall(id="a", name="get_weather", arguments={"city": "Lagos"}),
        ToolCall(id="b", name="get_weather", arguments={"city": "Accra"}),
    ]
    body = wire_of(
        user("Weather in Lagos and Accra?"),
        AIMessage("Checking.", tool_calls=calls),
        calls[0].respond({"temp_c": 31}),
        calls[1].respond("station offline", is_error=True),
        user("Summarise."),
    )
    blocks = [block for message in body["messages"] for block in message["content"]]

    assert "tools" not in body
    assert all(block["type"] == "text" for block in blocks)
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    texts = [block["text"] for block in blocks]
    assert '[called the tool get_weather with {"city": "Lagos"}]' in texts
    assert '[result of get_weather: {"temp_c": 31}]' in texts
    assert "[error from get_weather: station offline]" in texts
    assert texts[-1] == "Summarise."


def test_tool_history_stays_as_tool_blocks_when_tools_are_offered() -> None:
    call = ToolCall(id="a", name="get_weather", arguments={"city": "Lagos"})
    body = wire_of(user("x"), AIMessage("", tool_calls=[call]), call.respond("ok"), tools=[WEATHER])

    assert [b["type"] for m in body["messages"] for b in m["content"]] == ["text", "tool_use", "tool_result"]


# =============================================================================
# 5. thinking and effort
# =============================================================================
def test_no_reasoning_setting_sends_nothing() -> None:
    body = wire_of(user("hi"))

    assert "thinking" not in body
    assert "output_config" not in body


def test_effort_means_adaptive_thinking() -> None:
    body = wire_of(user("hi"), reasoning="low")

    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "low"}


def test_unknown_effort_is_refused_not_rounded() -> None:
    with pytest.raises(UnsupportedParameterError, match="Accepted levels"):
        wire_of(user("hi"), model="claude-opus-4-6", reasoning="xhigh")


def test_manual_budget_on_a_model_that_has_it() -> None:
    body = wire_of(user("hi"), model=HAIKU_45, reasoning=2048)

    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert body["max_tokens"] >= 2048 + 8192 or body["max_tokens"] == 16000


def test_budget_rules() -> None:
    with pytest.raises(UnsupportedParameterError, match="budget_tokens"):
        wire_of(user("hi"), reasoning=2048)  # Sonnet 5.5 has no manual thinking

    with pytest.raises(UnsupportedParameterError, match="at least 1024"):
        wire_of(user("hi"), model=HAIKU_45, reasoning=500)

    with pytest.raises(UnsupportedParameterError, match="below max_tokens"):
        wire_of(user("hi"), model=HAIKU_45, reasoning=2048, max_tokens=2048)


def test_older_models_without_adaptive_or_effort() -> None:
    with pytest.raises(UnsupportedParameterError, match="no adaptive thinking"):
        wire_of(user("hi"), model=HAIKU_45, reasoning="high")


def test_reasoning_off_per_model() -> None:
    assert wire_of(user("hi"), model="claude-sonnet-5", reasoning=False)[
        "thinking"
    ] == {"type": "disabled"}
    assert wire_of(user("hi"), model="claude-haiku-5-5", reasoning="off")[
        "thinking"
    ] == {"type": "disabled"}
    assert wire_of(user("hi"), reasoning=False)["thinking"] == {
        "type": "between_tools"
    }  # Sonnet 5.5

    with pytest.raises(UnsupportedParameterError, match="cannot turn thinking off"):
        wire_of(user("hi"), model="claude-opus-5-5", reasoning=False)


def test_display_options() -> None:
    assert wire_of(user("hi"), reasoning={"effort": "high", "include_thoughts": True})[
        "thinking"
    ] == {"type": "adaptive", "display": "summarized"}
    assert (
        wire_of(user("hi"), reasoning={"effort": "high", "include_thoughts": False})[
            "thinking"
        ]["display"]
        == "omitted"
    )


# =============================================================================
# 6. structured output
# =============================================================================
def test_json_schema_goes_to_output_config() -> None:
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    body = wire_of(
        user("x"),
        response_format={
            "type": "json_schema",
            "name": "n",
            "json_schema": schema,
            "strict": False,
        },
    )

    assert body["output_config"]["format"] == {"type": "json_schema", "schema": schema}


def test_json_object_mode_is_refused_with_advice() -> None:
    with pytest.raises(UnsupportedParameterError, match="json schema|JSON schema"):
        wire_of(user("x"), response_format="json_object")


def test_format_and_effort_share_output_config() -> None:
    body = wire_of(
        user("x"),
        reasoning="high",
        response_format={
            "type": "json_schema",
            "name": "n",
            "json_schema": {"type": "object", "properties": {}},
            "strict": False,
        },
    )

    assert set(body["output_config"]) == {"effort", "format"}


# =============================================================================
# 7. reading replies
# =============================================================================
def test_usage_cache_and_thinking_tokens_and_cost() -> None:
    usage = {
        "input_tokens": 100,
        "cache_read_input_tokens": 800,
        "cache_creation_input_tokens": 100,
        "output_tokens": 300,
        "output_tokens_details": {"thinking_tokens": 200},
    }
    r = llm_for(Wire(message_body(usage=usage))).chat("hi")

    assert r.usage.input_tokens == 1000
    assert r.usage.cached_input_tokens == 800
    assert r.usage.cache_write_tokens == 100
    assert r.usage.reasoning_tokens == 200
    assert r.cost_usd is not None
    expected = (100 * 2.0 + 800 * 0.10 + 100 * 2.5 + 300 * 10.0) / 1_000_000

    assert r.cost_usd == pytest.approx(expected)


def test_thinking_blocks_round_trip_with_their_signature() -> None:
    reply = message_body(
        {"type": "thinking", "thinking": "hmm", "signature": "SIG=="},
        {"type": "redacted_thinking", "data": "ENC"},
        {"type": "text", "text": "answer"},
    )
    wire = Wire(reply)
    llm = llm_for(wire)
    first = llm.chat("q")

    assert first.reasoning == "hmm"
    assert first.text == "answer"

    llm.chat([user("q"), first.as_message(), user("again")])
    sent = wire.last["messages"][1]["content"]

    assert sent == [
        {"type": "thinking", "thinking": "hmm", "signature": "SIG=="},
        {"type": "redacted_thinking", "data": "ENC"},
        {"type": "text", "text": "answer"},
    ]


def test_reasoning_from_another_provider_is_not_sent() -> None:
    foreign = AIMessage([ReasoningPart(text="my thoughts"), TextPart(text="hi")])
    body = wire_of(user("a"), foreign, user("b"))

    assert body["messages"][1]["content"] == [{"type": "text", "text": "hi"}]


def test_server_tool_blocks_are_kept_and_echoed() -> None:
    block = {
        "type": "server_tool_use",
        "id": "srvtoolu_1",
        "name": "web_search",
        "input": {"query": "x"},
    }
    wire = Wire(message_body(block, {"type": "text", "text": "done"}))
    llm = llm_for(wire)
    first = llm.chat("search")
    kept = [p for p in first.message.parts if isinstance(p, ProviderPart)]

    assert kept[0].kind == "server_tool_use"

    llm.chat([user("search"), first.as_message(), user("more")])

    assert wire.last["messages"][1]["content"][0] == block


def test_citations_are_parsed() -> None:
    cite = {
        "type": "char_location",
        "cited_text": "abc",
        "document_title": "Doc",
        "start_char_index": 0,
        "end_char_index": 3,
    }
    r = llm_for(
        Wire(message_body({"type": "text", "text": "see", "citations": [cite]}))
    ).chat("q")
    citation = r.message.text_parts[0].citations[0]

    assert (
        citation.title,
        citation.cited_text,
        citation.start_index,
        citation.end_index,
    ) == ("Doc", "abc", 0, 3)


@pytest.mark.parametrize(
    ("reason", "finish"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_calls"),
        ("pause_turn", "pause"),
        ("refusal", "refusal"),
        ("brand_new", "other"),
    ],
)
def test_stop_reasons(reason: str, finish: str) -> None:
    r = llm_for(Wire(message_body(stop_reason=reason))).chat("q")

    assert r.finish_reason == finish
    assert r.provider_data["stop_reason"] == reason


def test_refusal_is_structured() -> None:
    r = llm_for(
        Wire(
            message_body(
                {"type": "text", "text": "I can't help with that."},
                stop_reason="refusal",
            )
        )
    ).chat("q")

    assert r.refusal == "I can't help with that."


def test_truncated_reply_is_reported() -> None:
    r = llm_for(Wire(message_body(stop_reason="max_tokens"))).chat("q", max_tokens=5)

    assert r.is_truncated


# =============================================================================
# 8. streaming
# =============================================================================
def test_text_stream() -> None:
    llm = llm_for(stream_events(text_stream("Hel", "lo", " there")))
    stream = llm.stream("hi")
    events = list(stream)
    text = "".join(e.text for e in events if isinstance(e, TextDelta))

    assert text == "Hello there"
    assert stream.response.text == "Hello there"
    assert stream.response.finish_reason == "stop"
    assert stream.response.usage.input_tokens == 20
    assert stream.response.usage.output_tokens == 9
    assert isinstance(events[-1], StreamEnd)


def test_tool_use_stream_uses_tool_counter_indexes() -> None:
    events = [
        START,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Okay"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_9",
                "name": "get_weather",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"city":'},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": ' "Lagos"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 30},
        },
        STOP,
    ]
    stream = llm_for(stream_events(sse(*events))).stream("w", tools=[WEATHER])
    seen = list(stream)

    starts = [e for e in seen if isinstance(e, ToolCallStart)]
    deltas = [e for e in seen if isinstance(e, ToolCallDelta)]

    assert [(s.index, s.id, s.name) for s in starts] == [(0, "toolu_9", "get_weather")]
    assert {d.index for d in deltas} == {0}
    assert stream.response.finish_reason == "tool_calls"
    assert stream.response.tool_calls[0].arguments == {"city": "Lagos"}
    assert stream.response.text == "Okay"


def test_thinking_stream_keeps_the_signature() -> None:
    events = [
        START,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Let me "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "think."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "SIG"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "42"},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {
                "output_tokens": 12,
                "output_tokens_details": {"thinking_tokens": 8},
            },
        },
        STOP,
    ]
    stream = llm_for(stream_events(sse(*events))).stream("q")
    seen = list(stream)
    parts = stream.response.message.parts

    assert any(isinstance(e, ReasoningDelta) and e.text == "Let me " for e in seen)
    assert isinstance(parts[0], ReasoningPart)
    assert parts[0].text == "Let me think."
    assert parts[0].signature == "SIG"
    assert stream.response.text == "42"
    assert stream.response.usage.reasoning_tokens == 8


def test_ping_and_unknown_events_are_ignored_or_passed_through() -> None:
    body = sse(START, {"type": "ping"}, {"type": "brand_new_event", "x": 1}, STOP)
    events = list(llm_for(stream_events(body)).stream("q"))

    assert isinstance(events[-1], StreamEnd)
    assert any(e.type == "stream.raw" for e in events)


def test_error_event_before_output_is_a_typed_error() -> None:
    body = sse(
        {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"},
        }
    )

    with pytest.raises(ServiceUnavailableError):
        list(llm_for(stream_events(body)).stream("q"))


def test_error_event_mid_stream_is_an_interruption_with_the_partial_text() -> None:
    body = sse(
        START,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "partial"},
        },
        {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"},
        },
    )
    stream = llm_for(stream_events(body)).stream("q")

    with pytest.raises(StreamInterruptedError) as info:
        list(stream)

    assert info.value.partial_text == "partial"


def test_stream_without_message_stop_is_an_interruption() -> None:
    body = sse(
        START,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    )

    with pytest.raises(StreamInterruptedError, match="message_stop"):
        list(llm_for(stream_events(body)).stream("q"))


def test_stream_request_sets_stream_true() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))

        return httpx2.Response(
            200, text=text_stream("hi"), headers={"content-type": "text/event-stream"}
        )

    list(llm_for(handler).stream("q"))

    assert seen[0]["stream"] is True
    assert "stream" not in wire_of(user("q"))


# =============================================================================
# 9. errors
# =============================================================================
def error_body(kind: str, message: str) -> dict[str, Any]:
    return {
        "type": "error",
        "error": {"type": kind, "message": message},
        "request_id": "req_err",
    }


@pytest.mark.parametrize(
    ("status", "kind", "expected"),
    [
        (401, "authentication_error", AuthenticationError),
        (429, "rate_limit_error", RateLimitError),
        (529, "overloaded_error", ServiceUnavailableError),
    ],
)
def test_http_errors_map_to_typed_errors(
    status: int, kind: str, expected: type[Exception]
) -> None:
    wire = Wire(
        error_body(kind, "nope"),
        status=status,
        headers={"request-id": "req_err", "retry-after": "3"},
    )

    with pytest.raises(expected) as info:
        llm_for(wire).chat("hi")

    assert "nope" in str(info.value)


def test_overloaded_is_retryable_and_rate_limit_carries_retry_after() -> None:
    wire = Wire(
        error_body("rate_limit_error", "slow down"),
        status=429,
        headers={"retry-after": "7", "request-id": "r"},
    )

    with pytest.raises(RateLimitError) as info:
        llm_for(wire).chat("hi")

    assert info.value.retryable
    assert info.value.retry_after == 7


# =============================================================================
# 10. the catalog
# =============================================================================
def test_catalog_prices_are_loaded_and_dated() -> None:
    cat = catalog()
    price = cat.price(SONNET)

    assert price is not None
    assert (price.input, price.output, price.cached_input, price.cache_write) == (
        2.0,
        10.0,
        0.10,
        2.5,
    )
    assert cat.price("claude-haiku-5-5-20261001") == cat.price("claude-haiku-5-5")


def test_haiku_55_long_prompts_use_the_higher_tier() -> None:
    from orqestra.core.usage import Usage

    price = catalog().price("claude-haiku-5-5")

    assert price is not None
    short = price.cost(Usage(input_tokens=50_000, output_tokens=1_000))
    long = price.cost(Usage(input_tokens=150_000, output_tokens=1_000))

    assert short == pytest.approx((50_000 * 0.10 + 1_000 * 0.50) / 1e6)
    assert long == pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6)


def test_catalog_agrees_with_the_traits_table() -> None:
    cat = catalog()

    for model, traits in config.MODEL_TRAITS.items():
        if cat.get(model) is None:
            continue

        caps = cat.capabilities(model)

        assert caps.temperature is traits.sampling, model
        assert tuple(cat.reasoning_efforts(model) or ()) == traits.efforts, model


def test_images_and_pdfs_are_allowed_audio_is_not() -> None:
    caps = catalog().capabilities(SONNET)

    assert caps.vision
    assert caps.accepts("document")
    assert not caps.accepts("audio")


def test_registered_as_anthropic() -> None:
    from orqestra.providers import get_provider_factory

    assert get_provider_factory("anthropic") is AnthropicProvider


def test_count_tokens_uses_the_free_endpoint_without_generation_fields() -> None:
    import asyncio

    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append((request.url.path, json.loads(request.content)))

        return httpx2.Response(200, json={"input_tokens": 42})

    provider = AnthropicProvider(api_key="k", transport=httpx2.MockTransport(handler))
    count = asyncio.run(provider.count_tokens(ChatRequest(messages=[system("Be brief."), user("hi")], model=SONNET, max_tokens=99)))

    assert count == 42
    assert seen[0][0] == "/v1/messages/count_tokens"
    assert "max_tokens" not in seen[0][1]
    assert seen[0][1]["system"] == "Be brief."
