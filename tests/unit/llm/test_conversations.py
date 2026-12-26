# tests/unit/llm/test_conversations.py
"""Chat conversations end to end: every way to write a conversation, multi-turn history, tool round trips, streaming,
the exact JSON sent to an OpenAI-style provider, reasoning-heavy and truncated replies, routing across a conversation,
and YAML configuration.

Two layers are checked on purpose:

* ``FakeProvider`` records the ``ChatRequest`` the client built, so these tests show what *a model receives*.
* ``TogetherProvider`` over ``httpx2.MockTransport`` records the JSON body, so they also show what goes *over the wire*.

Nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, TypeVar

import httpx2
import pytest

from orqestra.core.blocks import ImagePart, TextPart
from orqestra.core.context import FakeClock
from orqestra.core.errors import (
    AuthenticationError,
    ConfigFileError,
    ConversationError,
    InvalidMessageError,
    InvalidRequestError,
    ProviderServerError,
    RateLimitError,
    RoutingError,
    SecretInConfigError,
    StreamInterruptedError,
    UnsupportedFeatureError,
)
from orqestra.core.events import EventBus, ReasoningDelta, StreamEnd, TextDelta
from orqestra.core.messages import (
    AIMessage,
    DeveloperMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    assistant,
    developer,
    system,
    user,
)
from orqestra.core.settings import Settings, load_settings
from orqestra.core.types import ChatRequest, ModelCapabilities
from orqestra.llm import LLM, Model
from orqestra.providers import TogetherProvider
from orqestra.routing import Retry
from orqestra.testing import FakeProvider, Reply

T = TypeVar("T")
Handler = Callable[[httpx2.Request], httpx2.Response]

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
IMAGE_URL = "https://example.com/pictures/match.jpg"
WEATHER_TOOL: dict[str, Any] = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


# =============================================================================
# helpers
# =============================================================================
def make_llm(*replies: Any, **fake_kw: Any) -> tuple[LLM, FakeProvider]:
    """An ``LLM`` on a scripted fake provider (single attempt, no real waiting)."""
    fake = FakeProvider(list(replies), **fake_kw)
    llm = LLM("fake:m", settings=Settings(), providers={"fake": fake}, bus=EventBus(), clock=FakeClock(), retry=Retry(max_attempts=1))

    return llm, fake


def received(fake: FakeProvider, call: int = -1) -> list[tuple[str, str]]:
    """``(role, text)`` for each message the provider received on one call."""
    return [(m.role, m.text) for m in fake.requests[call].messages]


def wire_llm(handler: Handler, *, retry: Retry | None = None, **model_options: Any) -> LLM:
    """An ``LLM`` whose Together provider talks to ``handler`` instead of the internet."""
    provider = TogetherProvider(api_key="test-key", transport=httpx2.MockTransport(handler))

    return LLM(
        models=Model(f"together:{MODEL}", **model_options),
        settings=Settings(),
        providers={"together": provider},
        bus=EventBus(),
        clock=FakeClock(),
        retry=retry or Retry(max_attempts=1),
    )


def completion(content: str | None = "ok", **message: Any) -> dict[str, Any]:
    """A Chat Completions JSON body."""
    return {"id": "cmpl-1", "model": MODEL, "choices": [{"message": {"content": content, **message}, "finish_reason": "stop"}]}


class Wire:
    """Records request bodies and answers each request from a list of JSON bodies (the last one repeats)."""

    def __init__(self, *bodies: dict[str, Any], status: int = 200) -> None:
        self.bodies = list(bodies) or [completion()]
        self.status = status
        self.seen: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.seen.append(json.loads(request.content))
        self.headers.append(dict(request.headers))
        index = min(len(self.seen) - 1, len(self.bodies) - 1)

        return httpx2.Response(self.status, json=self.bodies[index])

    @property
    def last(self) -> dict[str, Any]:
        return self.seen[-1]


def sse(*chunks: dict[str, Any]) -> str:
    lines = [f"data: {json.dumps(chunk)}" for chunk in chunks]

    return "\n\n".join([*lines, "data: [DONE]"]) + "\n\n"


# =============================================================================
# 1. every way to write the same conversation
# =============================================================================
CANONICAL = [("system", "Be brief."), ("user", "hi"), ("assistant", "Hello!"), ("user", "How are you?")]

SHAPES: dict[str, Any] = {
    "builders": [system("Be brief."), user("hi"), assistant("Hello!"), user("How are you?")],
    "classes": [SystemMessage("Be brief."), HumanMessage("hi"), AIMessage("Hello!"), HumanMessage("How are you?")],
    "role/content dicts": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ],
    "tuples": [("system", "Be brief."), ("user", "hi"), ("assistant", "Hello!"), ("user", "How are you?")],
    "role aliases": [
        {"role": "sys", "content": "Be brief."},
        {"role": "human", "content": "hi"},
        {"role": "ai", "content": "Hello!"},
        {"role": "human", "content": "How are you?"},
    ],
    "gemini model role with parts": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "model", "parts": [{"text": "Hello!"}]},
        {"role": "user", "content": "How are you?"},
    ],
    "content as a list of text parts": [
        {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}]},
        {"role": "user", "content": [{"type": "text", "text": "How are you?"}]},
    ],
    "responses-style input_text": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": [{"type": "input_text", "text": "How are you?"}]},
    ],
    "mixed objects, dicts and tuples": [system("Be brief."), {"role": "user", "content": "hi"}, ("assistant", "Hello!"), HumanMessage("How are you?")],
}


@pytest.mark.parametrize("conversation", SHAPES.values(), ids=SHAPES.keys())
def test_every_conversation_shape_reaches_the_model_identically(conversation: Any) -> None:
    llm, fake = make_llm("fine")

    assert llm.chat(conversation).text == "fine"
    assert received(fake) == CANONICAL


def test_a_plain_string_is_one_user_message() -> None:
    llm, fake = make_llm()
    llm.chat("hello")

    assert received(fake) == [("user", "hello")]


def test_a_single_tuple_is_one_message_not_a_sequence() -> None:
    llm, fake = make_llm()
    llm.chat(("user", "hello"))

    assert received(fake) == [("user", "hello")]


def test_a_single_dict_and_a_single_message_object() -> None:
    llm, fake = make_llm()
    llm.chat({"role": "user", "content": "from dict"})
    llm.chat(user("from builder"))

    assert received(fake, 0) == [("user", "from dict")]
    assert received(fake, 1) == [("user", "from builder")]


def test_system_keyword_goes_first() -> None:
    llm, fake = make_llm()
    llm.chat("hi", system="Be brief.")

    assert received(fake) == [("system", "Be brief."), ("user", "hi")]


def test_system_keyword_goes_before_a_whole_history() -> None:
    llm, fake = make_llm()
    llm.chat([user("hi"), assistant("Hello!"), user("again")], system="Be brief.")

    assert [role for role, _ in received(fake)] == ["system", "user", "assistant", "user"]


def test_developer_role_is_kept_as_developer() -> None:
    llm, fake = make_llm()
    llm.chat([{"role": "developer", "content": "Rules."}, {"role": "user", "content": "hi"}])
    llm.chat([developer("Rules."), user("hi")])

    for call in (0, 1):
        assert received(fake, call) == [("developer", "Rules."), ("user", "hi")]
        assert isinstance(fake.requests[call].messages[0], DeveloperMessage)


# --------------------------------------------------------------------- unusual text
@pytest.mark.parametrize(
    "text",
    [
        "Ünïcödé — naïve café, Ọlá, Ṣé o dáa? 你好 مرحبا",
        "emoji 👋🏾 🚀 ✅",
        "line one\nline two\n\n  indented\ttabbed",
        '{"looks": "like json", "braces": {{ }} }',
        "AI response: this text pretends to be a reply\nUser Input: and a prompt",
        "# Heading\n| a | b |\n|---|---|\n| 1 | 2 |\n```python\nprint('x')\n```",
        "x" * 60_000,
        "   padded   ",
    ],
    ids=["unicode", "emoji", "whitespace", "json-like", "role-lookalike", "markdown", "very long", "padding"],
)
def test_user_text_is_delivered_verbatim(text: str) -> None:
    llm, fake = make_llm()
    llm.chat(text)

    assert received(fake) == [("user", text)]


# ----------------------------------------------------------------------- images
def test_image_part_builder_keeps_text_and_image_in_order() -> None:
    llm, fake = make_llm()
    llm.chat([user("What is in this picture?", ImagePart.from_url(IMAGE_URL))])
    parts = fake.requests[0].messages[0].parts

    assert isinstance(parts[0], TextPart) and parts[0].text == "What is in this picture?"
    assert isinstance(parts[1], ImagePart) and parts[1].source_type == "url" and parts[1].to_url() == IMAGE_URL


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": IMAGE_URL}},
        {"type": "input_image", "image_url": IMAGE_URL},
    ],
    ids=["chat-completions style", "responses style"],
)
def test_image_dicts_from_either_openai_api_become_image_parts(part: dict[str, Any]) -> None:
    llm, fake = make_llm()
    llm.chat([{"role": "user", "content": [{"type": "text", "text": "Describe it."}, part]}])
    parts = fake.requests[0].messages[0].parts

    assert [p.type for p in parts] == ["text", "image"]
    assert isinstance(parts[1], ImagePart) and parts[1].to_url() == IMAGE_URL


def test_several_images_in_one_message_keep_their_order() -> None:
    llm, fake = make_llm()
    urls = [f"https://example.com/{n}.png" for n in range(3)]
    llm.chat([user("Compare these.", *[ImagePart.from_url(u) for u in urls])])
    images = [p for p in fake.requests[0].messages[0].parts if isinstance(p, ImagePart)]

    assert [i.to_url() for i in images] == urls


# --------------------------------------------------------------- bad conversations
@pytest.mark.parametrize(
    ("conversation", "error"),
    [
        ([], InvalidRequestError),
        ([{"role": "user", "content": ""}], ConversationError),
        ([{"role": "tool", "tool_call_id": "ghost", "content": "orphan"}], ConversationError),
        ([{"content": "no role"}], InvalidMessageError),
        ([{"role": "wizard", "content": "hi"}], InvalidMessageError),
        ([12345], InvalidMessageError),
    ],
    ids=["empty list", "empty user message", "orphan tool result", "dict without role", "unknown role", "not a message"],
)
def test_bad_conversations_are_rejected_before_the_provider(conversation: Any, error: Any) -> None:
    llm, fake = make_llm("never")

    with pytest.raises(error):
        llm.chat(conversation)

    assert fake.calls == 0


def test_tool_calls_without_results_are_rejected_locally() -> None:
    llm, fake = make_llm("never")
    pending = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lagos"}'}}],
    }

    with pytest.raises(ConversationError):
        llm.chat([{"role": "user", "content": "weather?"}, pending])

    assert fake.calls == 0


# =============================================================================
# 2. multi-turn
# =============================================================================
def test_a_literal_history_list_is_resent_in_full_each_turn() -> None:
    llm, fake = make_llm(*[lambda request: f"reply to message {len(request.messages)}"] * 4)
    history: list[dict[str, Any]] = []

    for number, question in enumerate(["first", "second", "third", "fourth"], start=1):
        history.append({"role": "user", "content": question})
        response = llm.chat(history)
        history.append({"role": "assistant", "content": response.text})

        assert len(fake.requests[-1].messages) == 2 * number - 1
        assert response.text == f"reply to message {2 * number - 1}"

    assert [role for role, _ in received(fake)] == ["user", "assistant"] * 3 + ["user"]
    assert [text for role, text in received(fake) if role == "user"] == ["first", "second", "third", "fourth"]
    assert [text for role, text in received(fake) if role == "assistant"] == [
        "reply to message 1",
        "reply to message 3",
        "reply to message 5",
    ]


def test_appending_the_response_message_continues_the_chat() -> None:
    llm, fake = make_llm("Nice to meet you, Ola.", "Your name is Ola.")
    history: list[Any] = [user("My name is Ola.")]
    history.append(llm.chat(history).as_message())
    history.append(user("What is my name?"))
    answer = llm.chat(history)

    assert answer.text == "Your name is Ola."
    assert received(fake) == [
        ("user", "My name is Ola."),
        ("assistant", "Nice to meet you, Ola."),
        ("user", "What is my name?"),
    ]


def test_chat_does_not_modify_the_callers_history() -> None:
    llm, _ = make_llm("a", "b")
    history: list[Any] = [{"role": "user", "content": "hi"}]
    snapshot = json.dumps(history)
    llm.chat(history, system="Be brief.")
    llm.chat(history)

    assert json.dumps(history) == snapshot and len(history) == 1


def test_the_system_prompt_stays_first_through_a_long_chat() -> None:
    llm, fake = make_llm(lambda request: "ok")
    history: list[Any] = [system("You are a research assistant.")]

    for n in range(6):
        history.append(user(f"question {n}"))
        history.append(llm.chat(history).as_message())

    for call in fake.requests:
        assert call.messages[0].role == "system" and call.messages[0].text == "You are a research assistant."
        assert sum(m.role == "system" for m in call.messages) == 1


def test_a_reply_that_starts_with_whitespace_or_is_markdown_survives_the_round_trip() -> None:
    reply = "\n# Title\n\n> quote\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n---\n### 💡 Core Takeaway\n- point\n"
    llm, fake = make_llm(reply, "next")
    history: list[Any] = [user("report please")]
    history.append(llm.chat(history).as_message())
    history.append(user("thanks"))
    llm.chat(history)

    assert received(fake)[1] == ("assistant", reply)


def test_two_chats_do_not_share_history() -> None:
    llm, fake = make_llm()
    llm.chat([user("chat A")])
    llm.chat([user("chat B")])

    assert received(fake, 0) == [("user", "chat A")] and received(fake, 1) == [("user", "chat B")]


def test_message_dict_round_trip_keeps_a_conversation_intact() -> None:
    from orqestra.core.messages import messages_from_dicts, messages_to_dicts

    original = [system("Be brief."), user("hi", ImagePart.from_url(IMAGE_URL)), assistant("Hello!"), user("bye")]
    restored = messages_from_dicts(messages_to_dicts(original))
    llm, fake = make_llm()
    llm.chat(restored)

    assert [m.role for m in fake.requests[0].messages] == ["system", "user", "assistant", "user"]
    assert isinstance(fake.requests[0].messages[1].parts[1], ImagePart)


# =============================================================================
# 3. tool-calling conversations
# =============================================================================
def test_a_tool_call_and_its_result_round_trip_with_message_objects() -> None:
    llm, fake = make_llm(Reply.tool("get_weather", city="Lagos"), "It is 31C in Lagos.")
    history: list[Any] = [user("Weather in Lagos?")]
    first = llm.chat(history, tools=[WEATHER_TOOL])

    assert first.finish_reason == "tool_calls" and first.tool_calls[0].name == "get_weather"
    assert first.tool_calls[0].arguments == {"city": "Lagos"}

    call = first.tool_calls[0]
    history += [first.as_message(), call.respond({"temp_c": 31})]
    final = llm.chat(history, tools=[WEATHER_TOOL])
    sent = fake.requests[1].messages

    assert final.text == "It is 31C in Lagos." and final.finish_reason == "stop"
    assert [m.role for m in sent] == ["user", "assistant", "tool"]
    assert isinstance(sent[1], AIMessage) and sent[1].tool_calls[0].id == call.id
    assert isinstance(sent[2], ToolMessage) and sent[2].tool_call_id == call.id and "31" in sent[2].text


def test_openai_style_tool_dicts_are_understood() -> None:
    llm, fake = make_llm("Sunny.")
    llm.chat(
        [
            {"role": "user", "content": "Weather in Lagos?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lagos"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 31}'},
        ],
        tools=[WEATHER_TOOL],
    )
    sent = fake.requests[0].messages

    assert isinstance(sent[1], AIMessage) and sent[1].tool_calls[0].name == "get_weather"
    assert sent[1].tool_calls[0].arguments == {"city": "Lagos"}
    assert isinstance(sent[2], ToolMessage) and sent[2].tool_call_id == "call_1"


def test_parallel_tool_calls_are_all_returned_and_all_answered() -> None:
    llm, fake = make_llm(
        Reply.tools(("get_weather", {"city": "Lagos"}), ("get_weather", {"city": "Nairobi"})),
        "Lagos 31C, Nairobi 22C.",
    )
    history: list[Any] = [user("Compare Lagos and Nairobi.")]
    first = llm.chat(history, tools=[WEATHER_TOOL])

    assert [c.arguments["city"] for c in first.tool_calls] == ["Lagos", "Nairobi"]
    assert len({c.id for c in first.tool_calls}) == 2

    history.append(first.as_message())
    history += [call.respond({"temp_c": 31 if call.arguments["city"] == "Lagos" else 22}) for call in first.tool_calls]

    assert llm.chat(history, tools=[WEATHER_TOOL]).text == "Lagos 31C, Nairobi 22C."
    assert [m.role for m in fake.requests[1].messages] == ["user", "assistant", "tool", "tool"]


def test_a_tool_error_result_can_be_sent_back_to_the_model() -> None:
    llm, _ = make_llm(Reply.tool("get_weather", city="Atlantis"), "I could not find that city.")
    history: list[Any] = [user("Weather in Atlantis?")]
    first = llm.chat(history, tools=[WEATHER_TOOL])
    history += [first.as_message(), first.tool_calls[0].respond({"error": "unknown city"})]

    assert llm.chat(history, tools=[WEATHER_TOOL]).text == "I could not find that city."


# =============================================================================
# 4. streaming
# =============================================================================
def test_streamed_text_equals_the_final_response_text() -> None:
    llm, _ = make_llm("The quick brown fox", chunk_size=4)
    stream = llm.stream("hi")
    events = list(stream)
    streamed = "".join(e.text for e in events if isinstance(e, TextDelta))

    assert events[0].type == "stream.start" and isinstance(events[-1], StreamEnd)
    assert streamed == stream.response.text == "The quick brown fox"
    assert stream.response.finish_reason == "stop" and stream.response.attempts[0].ok


def test_a_streamed_chat_can_continue_as_a_multi_turn_conversation() -> None:
    llm, fake = make_llm("Pleased to meet you.", "You said you are Ola.", chunk_size=3)
    history: list[Any] = [user("I am Ola.")]
    first = llm.stream(history)
    first.collect()
    history.append(first.response.as_message())
    history.append(user("Who am I?"))
    second = llm.stream(history)

    assert "".join(second.text()) == "You said you are Ola."
    assert received(fake) == [("user", "I am Ola."), ("assistant", "Pleased to meet you."), ("user", "Who am I?")]


def test_async_streaming_matches_sync() -> None:
    llm, _ = make_llm("alpha beta gamma", "alpha beta gamma", chunk_size=5)

    async def collect() -> str:
        return "".join([piece async for piece in llm.astream("hi").text()])

    assert run(collect()) == "".join(llm.stream("hi").text()) == "alpha beta gamma"


def test_a_streamed_tool_call_is_assembled_into_the_response() -> None:
    llm, _ = make_llm(Reply.tool("get_weather", city="Lagos"))
    stream = llm.stream("Weather?", tools=[WEATHER_TOOL])
    stream.collect()

    assert stream.response.finish_reason == "tool_calls"
    assert stream.response.tool_calls[0].arguments == {"city": "Lagos"}


def test_a_stream_that_breaks_reports_what_arrived() -> None:
    llm, _ = make_llm(Reply("0123456789", error=ConnectionError("cut"), fail_after=2), chunk_size=3)
    seen: list[str] = []

    with pytest.raises(StreamInterruptedError) as caught:
        for event in llm.stream("hi"):
            if isinstance(event, TextDelta):
                seen.append(event.text)

    assert "".join(seen) == "012345" and caught.value.partial_text == "012345"


# =============================================================================
# 5. the exact JSON sent to an OpenAI-style provider (Together)
# =============================================================================
def test_wire_request_has_model_messages_and_token_limit() -> None:
    wire = Wire()
    wire_llm(wire, max_tokens=1024).chat("hi")

    assert wire.last["model"] == MODEL
    assert wire.last["messages"] == [{"role": "user", "content": "hi"}]
    assert wire.last["max_tokens"] == 1024
    assert wire.headers[0]["authorization"] == "Bearer test-key"


def test_wire_request_leaves_out_what_was_not_set() -> None:
    wire = Wire()
    wire_llm(wire).chat("hi")

    for key in ("temperature", "top_p", "max_tokens", "reasoning", "tools", "stream", "seed", "stop", "response_format"):
        assert key not in wire.last


def test_per_call_options_reach_the_wire() -> None:
    wire = Wire()
    wire_llm(wire, max_tokens=1024).chat("hi", temperature=0.3, max_tokens=50, seed=7, stop=["END"])

    assert wire.last["temperature"] == 0.3 and wire.last["max_tokens"] == 50
    assert wire.last["seed"] == 7 and wire.last["stop"] == ["END"]


def test_provider_options_are_merged_into_the_body() -> None:
    """The way to switch Together's reasoning off for a hybrid model."""
    wire = Wire()
    wire_llm(wire, max_tokens=1024, provider_options={"together": {"reasoning": {"enabled": False}}}).chat("hi")

    assert wire.last["reasoning"] == {"enabled": False}
    assert wire.last["max_tokens"] == 1024


def test_provider_options_for_another_provider_are_not_sent() -> None:
    wire = Wire()
    wire_llm(wire, provider_options={"openai": {"store": True}}).chat("hi")

    assert "store" not in wire.last


def test_wire_roles_for_a_full_conversation() -> None:
    wire = Wire()
    wire_llm(wire).chat([system("Be brief."), user("hi"), assistant("Hello!"), user("Again")])

    assert wire.last["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Again"},
    ]


def test_wire_image_message_uses_image_url_parts() -> None:
    wire = Wire()
    sees_images = ModelCapabilities(verified=True, input_modalities=("text", "image"))
    wire_llm(wire, capabilities=sees_images).chat([user("What is this?", ImagePart.from_url(IMAGE_URL))])

    assert wire.last["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": IMAGE_URL}}]}
    ]


def test_the_shipped_catalog_stops_an_image_going_to_a_text_only_together_model() -> None:
    """DeepSeek-V4.1-Flash cannot read images; the client refuses before any request is made."""
    wire = Wire()

    with pytest.raises(UnsupportedFeatureError):
        wire_llm(wire).chat([user("What is this?", ImagePart.from_url(IMAGE_URL))])

    assert wire.seen == []


def test_wire_tool_round_trip_shapes() -> None:
    tool_call = {"id": "call_9", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lagos"}'}}
    asks_for_tool = completion(None, tool_calls=[tool_call])
    asks_for_tool["choices"][0]["finish_reason"] = "tool_calls"
    wire = Wire(
        asks_for_tool,
        completion("It is 31C."),
    )
    llm = wire_llm(wire)
    history: list[Any] = [user("Weather in Lagos?")]
    first = llm.chat(history, tools=[WEATHER_TOOL])

    assert wire.seen[0]["tools"] == [{"type": "function", "function": {"name": "get_weather", "description": WEATHER_TOOL["description"], "parameters": WEATHER_TOOL["parameters"]}}]
    assert wire.seen[0]["tool_choice"] == "auto"
    assert first.finish_reason == "tool_calls" and first.tool_calls[0].id == "call_9"

    history += [first.as_message(), first.tool_calls[0].respond({"temp_c": 31})]
    llm.chat(history, tools=[WEATHER_TOOL])
    sent = wire.seen[1]["messages"]

    assert sent[1]["role"] == "assistant" and sent[1]["content"] is None
    assert sent[1]["tool_calls"] == [
        {"id": "call_9", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lagos"}'}}
    ]
    assert sent[2]["role"] == "tool" and sent[2]["tool_call_id"] == "call_9" and "31" in sent[2]["content"]


def test_wire_multi_turn_resends_everything_in_order() -> None:
    wire = Wire(completion("one"), completion("two"), completion("three"))
    llm = wire_llm(wire)
    history: list[Any] = []

    for question in ("q1", "q2", "q3"):
        history.append(user(question))
        history.append(llm.chat(history).as_message())

    assert [m["content"] for m in wire.seen[0]["messages"]] == ["q1"]
    assert [m["content"] for m in wire.seen[1]["messages"]] == ["q1", "one", "q2"]
    assert [(m["role"], m["content"]) for m in wire.seen[2]["messages"]] == [
        ("user", "q1"),
        ("assistant", "one"),
        ("user", "q2"),
        ("assistant", "two"),
        ("user", "q3"),
    ]


def test_the_models_reasoning_is_not_sent_back_in_later_turns() -> None:
    wire = Wire(completion("Hi there.", reasoning_content="The user greeted me, so I should greet back."), completion("Fine."))
    llm = wire_llm(wire)
    history: list[Any] = [user("hi")]
    first = llm.chat(history)
    history += [first.as_message(), user("how are you")]
    llm.chat(history)

    assert first.reasoning == "The user greeted me, so I should greet back." and first.text == "Hi there."
    assert wire.seen[1]["messages"][1] == {"role": "assistant", "content": "Hi there."}
    assert "greeted" not in json.dumps(wire.seen[1])


# =============================================================================
# 6. replies: reasoning, truncation, usage, errors
# =============================================================================
def test_reasoning_and_answer_are_kept_apart_with_usage() -> None:
    body = completion("Hello! How can I help?", reasoning_content="Short greeting.") | {
        "usage": {
            "prompt_tokens": 31,
            "completion_tokens": 185,
            "total_tokens": 216,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 150},
        }
    }
    r = wire_llm(Wire(body)).chat("hi")

    assert r.text == "Hello! How can I help?" and r.reasoning == "Short greeting."
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.total_tokens) == (31, 185, 216)
    assert r.usage.reasoning_tokens == 150 and r.finish_reason == "stop"
    assert r.cost_usd is not None and r.cost_usd > 0


def test_a_reply_cut_off_while_thinking_has_no_text_and_says_why() -> None:
    """The empty-answer case: all of max_tokens was spent on reasoning."""
    body = {
        "id": "cmpl-2",
        "model": MODEL,
        "choices": [{"message": {"content": "", "reasoning_content": "Let me think about how to describe this person..."}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 80, "completion_tokens": 1024, "total_tokens": 1104, "completion_tokens_details": {"reasoning_tokens": 1024}},
    }
    r = wire_llm(Wire(body), max_tokens=1024).chat("Describe me in the best possible way.")

    assert r.text == "" and r.finish_reason == "length"
    assert r.usage.output_tokens == 1024 and r.usage.reasoning_tokens == 1024
    assert r.reasoning.startswith("Let me think")


def test_a_reply_cut_off_while_answering_keeps_the_partial_text() -> None:
    body = completion("The core pillars are: 1. **Agent definition layer** — SDK") | {
        "choices": [{"message": {"content": "The core pillars are: 1. **Agent definition layer** — SDK"}, "finish_reason": "length"}]
    }
    r = wire_llm(Wire(body), max_tokens=20).chat("List the pillars.")

    assert r.finish_reason == "length" and r.text.endswith("SDK")


@pytest.mark.parametrize(
    ("status", "error"),
    [(401, AuthenticationError), (429, RateLimitError), (500, ProviderServerError), (400, InvalidRequestError)],
)
def test_http_errors_become_orqestra_errors(status: int, error: type[Exception]) -> None:
    wire = Wire({"error": {"message": "nope", "type": "x"}}, status=status)

    with pytest.raises(error):
        wire_llm(wire).chat("hi")


def test_a_transient_server_error_is_retried_and_recorded() -> None:
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1

        if calls["n"] == 1:
            return httpx2.Response(503, json={"error": {"message": "overloaded"}})

        return httpx2.Response(200, json=completion("recovered"))

    r = wire_llm(handler, retry=Retry(max_attempts=3)).chat("hi")

    assert r.text == "recovered" and calls["n"] == 2
    assert [a.ok for a in r.attempts] == [False, True]
    assert r.attempts[0].error_type is not None and r.attempts[0].status_code == 503 and r.attempts[0].retryable
    assert [a.kind for a in r.attempts] == ["primary", "retry"]


def test_an_invalid_request_is_not_retried() -> None:
    wire = Wire({"error": {"message": "bad"}}, status=400)

    with pytest.raises(InvalidRequestError):
        wire_llm(wire, retry=Retry(max_attempts=3)).chat("hi")

    assert len(wire.seen) == 1


# --------------------------------------------------------------------- streaming on the wire
def test_wire_stream_separates_reasoning_from_the_answer_and_reads_usage() -> None:
    seen: list[dict[str, Any]] = []
    text = sse(
        {"id": "s1", "model": MODEL, "choices": [{"delta": {"role": "assistant", "reasoning_content": "Think"}}]},
        {"choices": [{"delta": {"reasoning_content": "ing."}}]},
        {"choices": [{"delta": {"content": "Hello"}}]},
        {"choices": [{"delta": {"content": ", Ola!"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21, "completion_tokens_details": {"reasoning_tokens": 4}}},
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))

        return httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"})

    stream = wire_llm(handler, max_tokens=1024).stream("hi")
    events = list(stream)

    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Hello, Ola!"
    assert "".join(e.text for e in events if isinstance(e, ReasoningDelta)) == "Thinking."
    assert stream.response.text == "Hello, Ola!" and stream.response.reasoning == "Thinking."
    assert stream.response.finish_reason == "stop"
    assert (stream.response.usage.input_tokens, stream.response.usage.output_tokens) == (12, 9)
    assert stream.response.usage.reasoning_tokens == 4


def test_wire_stream_assembles_a_tool_call_from_fragments() -> None:
    text = sse(
        {"id": "s2", "choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_5", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Lagos"}'}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    )
    stream = wire_llm(lambda request: httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"})).stream(
        "Weather?", tools=[WEATHER_TOOL]
    )
    stream.collect()

    call = stream.response.tool_calls[0]

    assert (call.id, call.name, call.arguments) == ("call_5", "get_weather", {"city": "Lagos"})
    assert stream.response.finish_reason == "tool_calls"


# =============================================================================
# 7. routing and fallback across a conversation
# =============================================================================
def providers(**scripts: list[Any]) -> dict[str, FakeProvider]:
    return {name: FakeProvider(script, name=name) for name, script in scripts.items()}


def routed(models: list[Model], fakes: dict[str, FakeProvider], **kw: Any) -> LLM:
    return LLM(
        models=models,
        settings=Settings(),
        providers=fakes,
        bus=EventBus(),
        clock=FakeClock(),
        retry=kw.pop("retry", Retry(max_attempts=1)),
        **kw,
    )


def test_fallback_model_receives_the_identical_conversation() -> None:
    fakes = providers(a=[RateLimitError("slow down")], b=["answer from b"])
    llm = routed([Model("a:one", id="first"), Model("b:two", id="second")], fakes)
    conversation = [system("Be brief."), user("hi"), assistant("Hello!"), user("Summarize our chat.")]
    r = llm.chat(conversation)

    assert r.text == "answer from b" and r.model == "two"
    assert [a.kind for a in r.attempts] == ["primary", "fallback"]
    assert fakes["a"].requests[0].messages == fakes["b"].requests[0].messages
    assert r.routing is not None and r.routing.chain == ["first", "second"]


def test_an_image_conversation_skips_a_text_only_model_without_calling_it() -> None:
    text_only = Model("a:text", id="text", capabilities=ModelCapabilities(verified=True))
    vision = Model("b:vision", id="vision", capabilities=ModelCapabilities(verified=True, input_modalities=("text", "image")))
    fakes = providers(a=["I cannot see images"], b=["A football match."])
    r = routed([text_only, vision], fakes).chat([user("What teams are playing?", ImagePart.from_url(IMAGE_URL))])

    assert r.text == "A football match." and r.model == "vision"
    assert fakes["a"].calls == 0
    assert r.routing is not None and r.routing.candidates[0].skipped is not None


def test_text_conversations_still_use_the_first_model_even_if_it_is_text_only() -> None:
    text_only = Model("a:text", id="text", capabilities=ModelCapabilities(verified=True))
    vision = Model("b:vision", id="vision", capabilities=ModelCapabilities(verified=True, input_modalities=("text", "image")))
    fakes = providers(a=["plain answer"], b=["unused"])
    r = routed([text_only, vision], fakes).chat("hi")

    assert r.model == "text" and fakes["b"].calls == 0


def test_when_no_model_can_read_the_image_the_error_says_so() -> None:
    models = [
        Model(f"a:t{i}", id=f"t{i}", capabilities=ModelCapabilities(verified=True)) for i in range(2)
    ]
    fakes = providers(a=["x", "y"])

    with pytest.raises(RoutingError) as caught:
        routed(models, fakes).chat([user("What is this?", ImagePart.from_url(IMAGE_URL))])

    assert "t0" in str(caught.value) and fakes["a"].calls == 0


def test_one_text_only_model_refuses_an_image_before_the_network() -> None:
    fake = FakeProvider(["never"], capabilities=ModelCapabilities(verified=True))
    llm = LLM("fake:m", settings=Settings(), providers={"fake": fake}, bus=EventBus(), clock=FakeClock())

    with pytest.raises(UnsupportedFeatureError):
        llm.chat([user("What is this?", ImagePart.from_url(IMAGE_URL))])

    assert fake.calls == 0


# =============================================================================
# 8. YAML configuration
# =============================================================================
def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

    return path


TWO_MODELS = """
llm:
  max_tokens: 1024
  models:
    - id: first
      model: a:one
    - id: second
      model: b:two
  routing:
    strategy: priority
  retry:
    max_attempts: 1
  fallback:
    order: priority
    cooldown: 60
"""


def test_a_yaml_file_in_a_parent_folder_is_found_from_a_notebook_folder(tmp_path: Path) -> None:
    file = write(tmp_path / "project" / "llm.yml", TWO_MODELS)
    settings = load_settings(cwd=tmp_path / "project" / "notebooks" / "deep", home=tmp_path / "nohome", environ={})

    assert [m.id for m in settings.llm.models] == ["first", "second"]
    assert [Path(p) for p in settings.source_files] == [file]


def test_the_nearest_folder_with_any_config_file_wins(tmp_path: Path) -> None:
    """A stray orqestra.yaml next to the notebook hides the llm.yml in the project root."""
    write(tmp_path / "project" / "llm.yml", TWO_MODELS)
    write(tmp_path / "project" / "notebooks" / "orqestra.yaml", "llm:\n  temperature: 0.2\n")
    settings = load_settings(cwd=tmp_path / "project" / "notebooks", home=tmp_path / "nohome", environ={})

    assert len(settings.llm.models) == 0
    assert [Path(p).name for p in settings.source_files] == ["orqestra.yaml"]


def test_without_any_config_file_no_source_is_reported(tmp_path: Path) -> None:
    settings = load_settings(cwd=tmp_path, home=tmp_path / "nohome", environ={})

    assert not settings.source_files and not list(settings.llm.models)


def test_an_explicit_path_that_does_not_exist_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigFileError):
        load_settings(tmp_path / "missing.yml", search=False, environ={})


def test_a_plaintext_api_key_in_yaml_is_refused(tmp_path: Path) -> None:
    file = write(tmp_path / "llm.yml", "llm:\n  models:\n    - id: a\n      model: openai:gpt-4o\n      api_key: sk-this-is-a-real-looking-secret-1234567890\n")

    with pytest.raises(SecretInConfigError):
        load_settings(file, search=False, environ={})


def test_an_environment_reference_for_a_key_is_resolved_only_when_used_and_never_shown(tmp_path: Path) -> None:
    file = write(tmp_path / "llm.yml", "llm:\n  models:\n    - id: a\n      model: together:some/model\n      api_key: ${TOGETHER_API_KEY}\n")
    environ = {"TOGETHER_API_KEY": "tok-resolved-value-123"}
    settings = load_settings(file, search=False, environ=environ)

    assert [m.id for m in settings.llm.models] == ["a"]
    assert "tok-resolved-value-123" not in repr(settings) and "tok-resolved-value-123" not in json.dumps(settings.to_dict(mode="json"), default=str)
    assert settings.api_key("a", environ=environ) == "tok-resolved-value-123"


def test_yaml_models_route_and_fall_back_like_code_models(tmp_path: Path) -> None:
    settings = load_settings(write(tmp_path / "llm.yml", TWO_MODELS), search=False, environ={})
    fakes = providers(a=[RateLimitError("limit")], b=["from the second model"])
    llm = LLM(settings=settings, providers=fakes, bus=EventBus(), clock=FakeClock())
    r = llm.chat("hi")

    assert r.text == "from the second model" and r.model == "two"
    assert [a.kind for a in r.attempts] == ["primary", "fallback"]
    assert r.routing is not None and r.routing.chain == ["first", "second"]


def test_yaml_defaults_reach_every_request(tmp_path: Path) -> None:
    settings = load_settings(write(tmp_path / "llm.yml", TWO_MODELS), search=False, environ={})
    fakes = providers(a=["ok"], b=["ok"])
    LLM(settings=settings, providers=fakes, bus=EventBus(), clock=FakeClock()).chat("hi")

    assert fakes["a"].requests[0].max_tokens == 1024


def test_yaml_provider_options_reach_the_wire(tmp_path: Path) -> None:
    file = write(
        tmp_path / "llm.yml",
        f"""
llm:
  models:
    - id: flash
      model: together:{MODEL}
      max_tokens: 1024
      provider_options:
        together:
          reasoning:
            enabled: false
""",
    )
    settings = load_settings(file, search=False, environ={})
    wire = Wire()
    provider = TogetherProvider(api_key="k", transport=httpx2.MockTransport(wire))
    LLM(settings=settings, providers={"together": provider}, bus=EventBus(), clock=FakeClock()).chat("hi")

    assert wire.last["reasoning"] == {"enabled": False} and wire.last["max_tokens"] == 1024 and wire.last["model"] == MODEL


def test_yaml_with_an_unknown_routing_target_is_rejected(tmp_path: Path) -> None:
    file = write(
        tmp_path / "llm.yml",
        "llm:\n  models:\n    - id: a\n      model: a:one\n  routing:\n    prefer: [does-not-exist]\n",
    )

    with pytest.raises(ConfigFileError):
        load_settings(file, search=False, environ={})


def test_chat_request_objects_are_accepted_directly() -> None:
    llm, fake = make_llm()
    llm.chat(ChatRequest(messages=[user("via request object")], model="m", max_tokens=33))

    assert received(fake) == [("user", "via request object")] and fake.requests[0].max_tokens == 33
