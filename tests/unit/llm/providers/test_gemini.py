# tests/unit/llm/providers/test_gemini.py
"""The Gemini adapter, offline: the exact JSON sent, replies parsed, the stream, thinking rules, errors and prices.

``httpx2.MockTransport`` stands in for generativelanguage.googleapis.com, so every test shows what goes over the wire.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from orqestra.catalog import ModelCatalog, get_catalog, price_for
from orqestra.core.blocks import ImagePart, ReasoningPart, TextPart, ToolCall
from orqestra.core.context import FakeClock
from orqestra.core.errors import (
    AuthenticationError,
    InvalidRequestError,
    MissingCredentialsError,
    RateLimitError,
    StreamInterruptedError,
    UnsupportedFeatureError,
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
from orqestra.core.messages import AIMessage, ToolMessage, assistant, system, user
from orqestra.core.settings import Settings
from orqestra.core.types import ChatRequest, ResponseFormat
from orqestra.llm import LLM, Model
from orqestra.llm.providers.gemini import config
from orqestra.llm.providers.gemini.translate import build_request
from orqestra.providers import GeminiProvider
from orqestra.routing import Retry

Handler = Callable[[httpx2.Request], httpx2.Response]

FLASH = "gemini-3.8-flash"
LITE = "gemini-3.1-flash-lite"
PRO25 = "gemini-2.5-pro"
FLASH25 = "gemini-2.5-flash"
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
def reply(*parts: dict[str, Any], finish: str = "STOP", **extra: Any) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": list(parts) or [{"text": "ok"}]},
                "finishReason": finish,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 5,
            "totalTokenCount": 17,
        },
        "modelVersion": FLASH,
        "responseId": "resp_1",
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
        self.bodies = list(bodies) or [reply()]
        self.status = status
        self.reply_headers = headers or {}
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


def llm_for(handler: Handler, model: str = FLASH, **options: Any) -> LLM:
    provider = GeminiProvider(api_key="g-test", transport=httpx2.MockTransport(handler))

    return LLM(
        models=Model(f"gemini:{model}", **options),
        settings=Settings(),
        providers={"gemini": provider},
        bus=EventBus(),
        clock=FakeClock(),
        retry=Retry(max_attempts=1),
    )


def wire_of(*messages: Any, model: str = FLASH, **kw: Any) -> dict[str, Any]:
    """The body ``build_request`` makes (no network)."""
    return build_request(
        ChatRequest(messages=list(messages), model=model, **kw), model=model
    )


def config_of(*messages: Any, model: str = FLASH, **kw: Any) -> dict[str, Any]:
    return wire_of(*messages, model=model, **kw).get("generationConfig", {})


def catalog() -> ModelCatalog:
    found = get_catalog("gemini")
    assert found is not None

    return found


def sse(*chunks: dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks)


def stream_events(text: str) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, text=text, headers={"content-type": "text/event-stream"}
        )

    return handler


def chunk(
    *parts: dict[str, Any],
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": list(parts)}}

    if finish:
        candidate["finishReason"] = finish

    out: dict[str, Any] = {
        "candidates": [candidate],
        "modelVersion": FLASH,
        "responseId": "resp_s",
    }

    if usage:
        out["usageMetadata"] = usage

    return out


# =============================================================================
# connection
# =============================================================================
def test_missing_key_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(MissingCredentialsError) as info:
        GeminiProvider()

    assert "GEMINI_API_KEY" in str(info.value)


def test_key_falls_back_to_google_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "from-google")

    assert GeminiProvider().api_key == "from-google"

    monkeypatch.setenv("GEMINI_API_KEY", "from-gemini")

    assert GeminiProvider().api_key == "from-gemini"


def test_request_goes_to_the_model_path_with_the_key_header() -> None:
    wire = Wire()
    llm_for(wire).chat("hi")
    request = wire.requests[0]

    assert (
        str(request.url)
        == f"https://generativelanguage.googleapis.com/v1beta/models/{FLASH}:generateContent"
    )
    assert request.headers["x-goog-api-key"] == "g-test"
    assert "authorization" not in request.headers


def test_models_prefix_is_accepted() -> None:
    wire = Wire()
    llm_for(wire, model=f"models/{FLASH}").chat("hi")

    assert wire.requests[0].url.path.endswith(f"/models/{FLASH}:generateContent")


def test_google_is_an_alias_of_gemini() -> None:
    from orqestra.providers import get_provider_factory

    assert get_provider_factory("google") is GeminiProvider


# =============================================================================
# messages
# =============================================================================
def test_system_text_roles_and_merging() -> None:
    body = wire_of(system("Be brief."), user("a"), user("b"), assistant("c"), user("d"))

    assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "a"}, {"text": "b"}]},
        {"role": "model", "parts": [{"text": "c"}]},
        {"role": "user", "parts": [{"text": "d"}]},
    ]


def test_images_become_inline_data_or_file_uri() -> None:
    inline = ImagePart(source_type="base64", data="aGk=", media_type="image/png")
    remote = ImagePart.from_url("https://x.test/a.jpg", media_type="image/jpeg")
    parts = wire_of(user(["look", inline, remote]))["contents"][0]["parts"]

    assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": "aGk="}}
    assert parts[2] == {
        "fileData": {"fileUri": "https://x.test/a.jpg", "mimeType": "image/jpeg"}
    }


def test_tool_loop_pairs_results_with_function_names() -> None:
    call = ToolCall(id="c1", name="get_weather", arguments={"city": "Lagos"})
    body = wire_of(
        user("weather?"),
        AIMessage("", tool_calls=[call]),
        ToolMessage('{"temp": 31}', tool_call_id="c1"),
    )

    assert body["contents"][1] == {
        "role": "model",
        "parts": [
            {
                "functionCall": {
                    "id": "c1",
                    "name": "get_weather",
                    "args": {"city": "Lagos"},
                }
            }
        ],
    }
    assert body["contents"][2] == {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "id": "c1",
                    "name": "get_weather",
                    "response": {"result": {"temp": 31}},
                }
            }
        ],
    }


def test_parallel_results_share_one_user_turn_and_errors_are_marked() -> None:
    calls = [
        ToolCall(id="a", name="get_weather", arguments={}),
        ToolCall(id="b", name="get_weather", arguments={}),
    ]
    body = wire_of(
        user("go"),
        AIMessage("", tool_calls=calls),
        ToolMessage("sunny", tool_call_id="a"),
        ToolMessage("boom", tool_call_id="b", is_error=True),
    )
    parts = body["contents"][2]["parts"]

    assert [p["functionResponse"]["id"] for p in parts] == ["a", "b"]
    assert parts[0]["functionResponse"]["response"] == {"result": "sunny"}
    assert parts[1]["functionResponse"]["response"] == {"error": "boom"}


def test_a_result_without_its_call_is_refused() -> None:
    with pytest.raises(InvalidRequestError):
        wire_of(user("go"), ToolMessage("x", tool_call_id="ghost"))


def test_thought_signature_goes_back_on_its_function_call() -> None:
    call = ToolCall(id="c1", name="get_weather", arguments={})
    message = AIMessage(
        [ReasoningPart(signature="SIG", provider_data={"gemini_on": "call:c1"})],
        tool_calls=[call],
    )
    body = wire_of(user("w"), message, ToolMessage("ok", tool_call_id="c1"))

    assert body["contents"][1]["parts"] == [
        {
            "functionCall": {"id": "c1", "name": "get_weather", "args": {}},
            "thoughtSignature": "SIG",
        }
    ]


def test_unmarked_signature_attaches_to_the_first_function_call() -> None:
    calls = [
        ToolCall(id="a", name="get_weather", arguments={}),
        ToolCall(id="b", name="get_weather", arguments={}),
    ]
    body = wire_of(
        user("w"), AIMessage([ReasoningPart(signature="SIG")], tool_calls=calls)
    )
    parts = body["contents"][1]["parts"]

    assert parts[0]["thoughtSignature"] == "SIG"
    assert "thoughtSignature" not in parts[1]


def test_reasoning_from_another_provider_is_dropped() -> None:
    message = AIMessage([ReasoningPart(text="thinking..."), TextPart(text="answer")])

    assert wire_of(user("q"), message)["contents"][1]["parts"] == [{"text": "answer"}]


# =============================================================================
# parameters
# =============================================================================
def test_sampling_and_limits_map_to_generation_config() -> None:
    cfg = config_of(
        user("x"),
        model=LITE,
        temperature=0.5,
        top_p=0.9,
        top_k=20,
        max_tokens=300,
        stop=["END"],
        seed=7,
    )

    assert cfg == {
        "temperature": 0.5,
        "topP": 0.9,
        "topK": 20,
        "maxOutputTokens": 300,
        "stopSequences": ["END"],
        "seed": 7,
    }


def test_gemini_3_8_flash_refuses_sampling_parameters() -> None:
    with pytest.raises(UnsupportedParameterError, match="Remove"):
        wire_of(user("x"), temperature=0.2)


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemini-3.6-flash"])
@pytest.mark.parametrize("option", [{"temperature": 0}, {"top_p": 0.9}, {"top_k": 20}])
def test_models_with_deprecated_sampling_refuse_it_rather_than_have_it_ignored(model: str, option: dict[str, Any]) -> None:
    # Google ignores in-range temperature / top_p on these models without a warning, and rejects top_k
    with pytest.raises(UnsupportedParameterError, match="Remove"):
        wire_of(user("x"), model=model, **option)
    assert "temperature" not in config_of(user("x"), model=model)


def test_more_than_five_stop_sequences_are_refused() -> None:
    with pytest.raises(UnsupportedParameterError):
        wire_of(user("x"), stop=list("abcdef"))


def test_user_field_is_refused() -> None:
    with pytest.raises(UnsupportedParameterError):
        wire_of(user("x"), user="u1")


def test_tools_and_choices() -> None:
    body = wire_of(user("w"), tools=[WEATHER])

    assert body["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "get_weather",
                    "description": "Weather for a city.",
                    "parametersJsonSchema": WEATHER["parameters"],
                }
            ]
        }
    ]
    assert "toolConfig" not in body
    assert wire_of(user("w"), tools=[WEATHER], tool_choice="required")[
        "toolConfig"
    ] == {"functionCallingConfig": {"mode": "ANY"}}
    assert wire_of(user("w"), tools=[WEATHER], tool_choice="get_weather")[
        "toolConfig"
    ] == {
        "functionCallingConfig": {
            "mode": "ANY",
            "allowedFunctionNames": ["get_weather"],
        }
    }
    assert wire_of(user("w"), tools=[WEATHER], tool_choice="none")["toolConfig"] == {
        "functionCallingConfig": {"mode": "NONE"}
    }


def test_a_tool_without_parameters_sends_no_schema() -> None:
    body = wire_of(user("w"), tools=[{"name": "ping", "description": "Ping."}])

    assert body["tools"][0]["functionDeclarations"][0] == {
        "name": "ping",
        "description": "Ping.",
    }


def test_single_tool_calls_cannot_be_forced() -> None:
    with pytest.raises(UnsupportedParameterError):
        wire_of(user("w"), tools=[WEATHER], parallel_tool_calls=False)


def test_json_schema_and_json_mode() -> None:
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
    }
    cfg = config_of(
        user("x"),
        response_format=ResponseFormat(type="json_schema", json_schema=schema),
    )

    assert cfg["responseMimeType"] == "application/json"
    assert cfg["responseJsonSchema"]["properties"] == {"n": {"type": "integer"}}
    assert config_of(user("x"), response_format="json") == {
        "responseMimeType": "application/json"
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
            "gemini": {
                "tools": [{"googleSearch": {}}],
                "safetySettings": [
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}
                ],
                "generationConfig": {"mediaResolution": "MEDIA_RESOLUTION_HIGH"},
            }
        },
        max_tokens=50,
    )

    assert body["tools"][1] == {"googleSearch": {}}
    assert body["safetySettings"][0]["threshold"] == "BLOCK_NONE"
    assert body["generationConfig"] == {
        "maxOutputTokens": 50,
        "mediaResolution": "MEDIA_RESOLUTION_HIGH",
    }


# =============================================================================
# thinking
# =============================================================================
def test_levels_for_gemini_3() -> None:
    assert config_of(user("x"), reasoning="low")["thinkingConfig"] == {
        "thinkingLevel": "low"
    }
    assert config_of(user("x"), model=LITE, reasoning="minimal")["thinkingConfig"] == {
        "thinkingLevel": "minimal"
    }


def test_a_level_the_model_lacks_is_refused() -> None:
    with pytest.raises(UnsupportedParameterError, match="minimal"):
        wire_of(user("x"), reasoning="minimal")  # 3.8 Flash has no 'minimal'


def test_budget_for_gemini_2_5_and_its_range() -> None:
    assert config_of(user("x"), model=PRO25, reasoning=2048)["thinkingConfig"] == {
        "thinkingBudget": 2048
    }

    with pytest.raises(UnsupportedParameterError, match="128"):
        wire_of(user("x"), model=PRO25, reasoning=50)

    with pytest.raises(UnsupportedParameterError, match="level"):
        wire_of(user("x"), reasoning=2048)  # Gemini 3 takes levels

    with pytest.raises(UnsupportedParameterError, match="budget"):
        wire_of(user("x"), model=PRO25, reasoning="high")  # Gemini 2.5 takes budgets


def test_reasoning_off_per_model() -> None:
    assert config_of(user("x"), model=FLASH25, reasoning="off")["thinkingConfig"] == {
        "thinkingBudget": 0
    }
    assert config_of(user("x"), model=LITE, reasoning="off")["thinkingConfig"] == {
        "thinkingLevel": "minimal"
    }

    for model in (FLASH, PRO25):
        with pytest.raises(UnsupportedParameterError, match="cannot turn thinking off"):
            wire_of(user("x"), model=model, reasoning="off")


def test_thought_summaries_are_requested() -> None:
    cfg = config_of(user("x"), reasoning={"effort": "low", "include_thoughts": True})

    assert cfg["thinkingConfig"] == {"thinkingLevel": "low", "includeThoughts": True}


def test_unknown_model_is_not_checked_locally() -> None:
    cfg = config_of(
        user("x"), model="gemini-9-flash", reasoning="high", temperature=0.3
    )

    assert cfg["thinkingConfig"] == {"thinkingLevel": "high"}
    assert cfg["temperature"] == 0.3


# =============================================================================
# response
# =============================================================================
def test_text_reply_usage_and_ids() -> None:
    wire = Wire(
        reply(
            {"text": "Hello"},
            usageMetadata={
                "promptTokenCount": 10,
                "candidatesTokenCount": 4,
                "thoughtsTokenCount": 6,
                "cachedContentTokenCount": 3,
            },
        )
    )
    response = llm_for(wire).chat("hi")

    assert response.text == "Hello"
    assert response.finish_reason == "stop"
    assert response.provider == "gemini"
    assert response.model == FLASH
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 10  # 4 answer + 6 thinking
    assert response.usage.reasoning_tokens == 6
    assert response.usage.cached_input_tokens == 3
    assert response.usage.cost_usd is not None


def test_function_call_reply_keeps_the_signature_for_the_next_turn() -> None:
    wire = Wire(
        reply(
            {
                "functionCall": {
                    "id": "fc1",
                    "name": "get_weather",
                    "args": {"city": "Lagos"},
                },
                "thoughtSignature": "SIG",
            }
        ),
        reply({"text": "It is 31C."}),
    )
    llm = llm_for(wire)
    first = llm.chat("weather?", tools=[WEATHER])

    assert first.finish_reason == "tool_calls"
    assert first.tool_calls[0].arguments == {"city": "Lagos"}
    assert first.tool_calls[0].id == "fc1"

    second = llm.chat(
        [
            user("weather?"),
            first.message,
            ToolMessage('{"temp": 31}', tool_call_id="fc1"),
        ],
        tools=[WEATHER],
    )
    echoed = wire.last["contents"][1]["parts"][0]

    assert echoed["thoughtSignature"] == "SIG"
    assert echoed["functionCall"]["id"] == "fc1"
    assert second.text == "It is 31C."


def test_thought_summary_is_reasoning_not_text() -> None:
    wire = Wire(reply({"text": "weighing it", "thought": True}, {"text": "42"}))
    response = llm_for(wire).chat(
        "q", reasoning={"effort": "low", "include_thoughts": True}
    )

    assert response.text == "42"
    assert any(
        isinstance(p, ReasoningPart) and p.text == "weighing it"
        for p in response.message.parts
    )


def test_finish_reasons() -> None:
    assert (
        llm_for(Wire(reply({"text": "cut"}, finish="MAX_TOKENS")))
        .chat("x")
        .finish_reason
        == "length"
    )
    assert (
        llm_for(Wire(reply({"text": "no"}, finish="SAFETY"))).chat("x").finish_reason
        == "content_filter"
    )
    assert (
        llm_for(Wire(reply({"text": "x"}, finish="MALFORMED_FUNCTION_CALL")))
        .chat("x")
        .finish_reason
        == "error"
    )


def test_safety_stop_carries_a_refusal() -> None:
    response = llm_for(Wire(reply(finish="SAFETY"))).chat("x")

    assert response.message.refusal is not None


def test_blocked_prompt_has_no_candidates() -> None:
    body = {
        "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
        "usageMetadata": {"promptTokenCount": 3},
    }
    response = llm_for(Wire(body)).chat("x")

    assert response.finish_reason == "content_filter"
    assert response.message.refusal is not None
    assert "PROHIBITED_CONTENT" in response.message.refusal.reason


def test_code_execution_parts_survive_as_provider_parts() -> None:
    part = {"executableCode": {"language": "PYTHON", "code": "print(1)"}}
    response = llm_for(Wire(reply(part, {"text": "done"}))).chat("x")
    kept = [p for p in response.message.parts if p.type == "provider"]

    assert kept and kept[0].data == part
    assert wire_of(user("x"), response.message)["contents"][1]["parts"][0] == part


def test_grounding_sources_become_citations() -> None:
    grounding = {"groundingChunks": [{"web": {"uri": "https://a.test", "title": "A"}}]}
    body = reply({"text": "Lagos is big."})
    body["candidates"][0]["groundingMetadata"] = grounding
    response = llm_for(Wire(body)).chat("x")
    text = next(p for p in response.message.parts if isinstance(p, TextPart))

    assert text.citations[0].url == "https://a.test"


def test_a_reply_without_candidates_or_block_is_invalid() -> None:
    from orqestra.core.errors import InvalidResponseError

    with pytest.raises(InvalidResponseError):
        llm_for(Wire({"usageMetadata": {}})).chat("x")


# =============================================================================
# streaming
# =============================================================================
def test_text_stream() -> None:
    text = sse(
        chunk({"text": "Hel"}),
        chunk(
            {"text": "lo"}, usage={"promptTokenCount": 20, "candidatesTokenCount": 2}
        ),
        chunk(
            {"text": " there"},
            finish="STOP",
            usage={"promptTokenCount": 20, "candidatesTokenCount": 4},
        ),
    )
    stream = llm_for(stream_events(text)).stream("hi")
    events = list(stream)

    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello there"
    assert stream.response.text == "Hello there"
    assert stream.response.finish_reason == "stop"
    assert stream.response.usage.input_tokens == 20
    assert stream.response.usage.output_tokens == 4
    assert isinstance(events[-1], StreamEnd)


def test_request_is_the_sse_endpoint() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)

        return httpx2.Response(200, text=sse(chunk({"text": "x"}, finish="STOP")))

    list(llm_for(handler).stream("hi"))

    assert seen[0].url.path.endswith(f"/models/{FLASH}:streamGenerateContent")
    assert seen[0].url.params["alt"] == "sse"


def test_function_call_stream_is_one_start_and_one_delta() -> None:
    call = {
        "functionCall": {"id": "fc9", "name": "get_weather", "args": {"city": "Accra"}},
        "thoughtSignature": "SIG",
    }
    stream = llm_for(stream_events(sse(chunk(call, finish="STOP")))).stream(
        "w", tools=[WEATHER]
    )
    events = list(stream)
    starts = [e for e in events if isinstance(e, ToolCallStart)]
    deltas = [e for e in events if isinstance(e, ToolCallDelta)]

    assert [(s.index, s.id, s.name) for s in starts] == [(0, "fc9", "get_weather")]
    assert json.loads(deltas[0].arguments) == {"city": "Accra"}
    assert any(isinstance(e, ReasoningDelta) and e.signature == "SIG" for e in events)
    assert stream.response.finish_reason == "tool_calls"
    assert stream.response.tool_calls[0].arguments == {"city": "Accra"}


def test_thought_summary_stream() -> None:
    text = sse(
        chunk({"text": "hmm", "thought": True}),
        chunk({"text": "Answer"}, finish="STOP"),
    )
    events = list(
        llm_for(stream_events(text)).stream(
            "q", reasoning={"effort": "low", "include_thoughts": True}
        )
    )

    assert [e.text for e in events if isinstance(e, ReasoningDelta)] == ["hmm"]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Answer"]


def test_stream_without_a_finish_reason_is_interrupted() -> None:
    text = sse(chunk({"text": "par"}))

    with pytest.raises(StreamInterruptedError) as info:
        list(llm_for(stream_events(text)).stream("hi"))

    assert info.value.partial_text == "par"


def test_error_object_in_the_stream_is_typed() -> None:
    text = sse(
        chunk({"text": "a"}),
        {
            "error": {
                "code": 429,
                "message": "slow down",
                "status": "RESOURCE_EXHAUSTED",
            }
        },
    )

    with pytest.raises(StreamInterruptedError):
        list(llm_for(stream_events(text)).stream("hi"))


# =============================================================================
# errors, tokens, catalog
# =============================================================================
@pytest.mark.parametrize(
    ("status", "name", "expected"),
    [
        (401, "UNAUTHENTICATED", AuthenticationError),
        (429, "RESOURCE_EXHAUSTED", RateLimitError),
    ],
)
def test_http_errors_map_to_typed_errors(
    status: int, name: str, expected: type[Exception]
) -> None:
    body = {"error": {"code": status, "message": "nope", "status": name}}

    with pytest.raises(expected):
        llm_for(Wire(body, status=status)).chat("x")


def test_count_tokens() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)

        return httpx2.Response(200, json={"totalTokens": 41})

    provider = GeminiProvider(api_key="k", transport=httpx2.MockTransport(handler))

    import asyncio

    count = asyncio.run(
        provider.count_tokens(ChatRequest(messages=[user("hello")], model=FLASH))
    )
    body = json.loads(seen[0].content)

    assert count == 41
    assert seen[0].url.path.endswith(f"/models/{FLASH}:countTokens")
    assert body["generateContentRequest"]["model"] == f"models/{FLASH}"
    assert body["generateContentRequest"]["contents"][0]["parts"] == [{"text": "hello"}]


def test_catalog_prices_and_limits() -> None:
    price = price_for("gemini", FLASH)
    pro = price_for("gemini", "gemini-3.1-pro-preview")

    assert price is not None and (price.input, price.output, price.cached_input) == (
        0.75,
        3.75,
        0.075,
    )
    assert pro is not None and pro.tiers[0].above_input_tokens == 200000
    assert catalog().capabilities(FLASH).temperature is False
    assert catalog().capabilities(FLASH).max_output_tokens == 64000


def test_every_listed_model_has_traits() -> None:
    listed = {info.id for info in catalog().models()}

    assert listed - set(config.MODEL_TRAITS) == set()
