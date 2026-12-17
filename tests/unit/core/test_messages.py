"""Tests for orqestra.core.messages."""

from __future__ import annotations

import copy
import json
import pickle

import pytest

from orqestra.core import (
    AIMessage,
    AssistantMessage,
    BaseMessage,
    ConversationError,
    DeveloperMessage,
    HumanMessage,
    ImagePart,
    InvalidMessageError,
    OrqestraError,
    ReasoningPart,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
    ai,
    assistant,
    coerce_message,
    coerce_messages,
    developer,
    format_messages,
    human,
    message_to_dict,
    messages_from_dicts,
    messages_to_dicts,
    split_system_messages,
    system,
    tool_result,
    user,
    validate_conversation,
)

IMG = ImagePart.from_url("https://example.com/cat.png")


# ------------------------------------------------------------ names & aliases
def test_aliases_are_the_same_classes():
    assert UserMessage is HumanMessage
    assert AssistantMessage is AIMessage
    assert isinstance(user("x"), UserMessage) and isinstance(assistant("x"), AssistantMessage)
    assert human is user and ai is assistant


def test_builders_produce_right_roles():
    assert user("a").role == "user" and assistant("a").role == "assistant"
    assert system("a").role == "system" and developer("a").role == "developer"
    assert isinstance(system("a"), SystemMessage) and isinstance(developer("a"), DeveloperMessage)
    assert all(isinstance(m, BaseMessage) for m in (user("a"), assistant("a"), system("a")))


def test_builder_content_shapes():
    assert user("hi").content == "hi"
    assert user().content == ""
    m = user("describe", IMG, name="amaka")
    assert [type(p).__name__ for p in m.parts] == ["TextPart", "ImagePart"] and m.name == "amaka"
    assert len(user("a", [IMG, IMG]).parts) == 3
    assert HumanMessage.of("a", IMG).has_media
    assert HumanMessage(content="kw").text == "kw"
    assert user(["a", "b"]).text == "ab"


# ------------------------------------------------------------ validation
def test_part_restrictions():
    with pytest.raises(InvalidMessageError, match="cannot contain 'image'"):
        system(IMG)
    with pytest.raises(InvalidMessageError):
        user(ReasoningPart(text="x"))
    with pytest.raises(InvalidMessageError):
        ToolMessage("x", tool_call_id=" ")
    assert assistant(ReasoningPart(text="t", signature="s"), "answer").reasoning == "t"


def test_errors_are_orqestra_and_value_errors():
    with pytest.raises(OrqestraError):
        HumanMessage("x", bogus=1)
    with pytest.raises(ValueError):
        HumanMessage("x", role="assistant")


def test_assistant_features():
    a = assistant(
        "ok",
        tool_calls=[{"id": "c1", "function": {"name": "f", "arguments": '{"x":1}'}}, ToolCall(name="g", id="c2")],
        refusal="no",
        reasoning_summary="sum",
    )
    assert a.has_tool_calls and a.tool_calls[0].arguments == {"x": 1}
    assert a.refusal is not None and a.refusal.reason == "no" and a.display_reasoning == "sum"
    with pytest.raises(InvalidMessageError, match="unique"):
        assistant(tool_calls=[ToolCall(name="f", id="c"), ToolCall(name="g", id="c")])
    with pytest.raises(InvalidMessageError):
        assistant(tool_calls=[5])
    with pytest.raises(InvalidMessageError):
        assistant(tool_calls=[{"id": "x"}])
    assert assistant(tool_calls=None).tool_calls == []
    assert not assistant(tool_calls=[ToolCall(name="f")]).is_empty
    assert assistant().is_empty and user().is_empty


def test_evolve_and_model_copy_validate():
    m = user("hi")
    assert m.evolve(content="yo").text == "yo"
    first = m.model_copy(update={"content": [{"text": "x"}]}).parts[0]
    assert isinstance(first, TextPart) and first.text == "x"
    with pytest.raises(InvalidMessageError):
        m.model_copy(update={"content": [ReasoningPart(text="x")]})
    with pytest.raises(TypeError):
        m.evolve(nope=1)


# ------------------------------------------------------------ tools
def test_respond_and_tool_result():
    call = ToolCall(name="get_weather", id="c1")
    msg = call.respond({"temp": 31})
    assert msg.tool_call_id == "c1" and msg.name == "get_weather" and json.loads(msg.text) == {"temp": 31}
    assert call.respond("x" * 100, max_chars=10).text.endswith("[truncated 90 chars]")
    assert tool_result("c1", "ok", is_error=True).is_error
    assert ToolResult.from_value("c1", {("a", 1): 2}).content


# ------------------------------------------------------------ coercion
@pytest.mark.parametrize(
    "item,cls",
    [
        ("hello", HumanMessage),
        (("system", "be nice"), SystemMessage),
        (("human", "x"), HumanMessage),
        (("ai", "x"), AIMessage),
        ({"role": "model", "parts": [{"text": "hi"}]}, AIMessage),
        ({"role": "function", "tool_call_id": "c", "content": "r"}, ToolMessage),
        ({"role": "developer", "content": "d"}, DeveloperMessage),
        (ToolResult(tool_call_id="c", content="r"), ToolMessage),
        ({"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}, AIMessage),
        ({"role": "assistant", "content": "x", "tool_calls": [{"id": "1", "name": "f", "input": {"a": 1}, "type": "tool_use"}]}, AIMessage),
    ],
)
def test_coerce_shapes(item, cls):
    assert type(coerce_message(item)) is cls


@pytest.mark.parametrize(
    "bad",
    [{"content": "x"}, {"role": "wizard", "content": "x"}, ("user",), (1, "x"), 42, {"role": "user", "content": "x", "zzz": 1},
     {"role": "user", "content": [{"type": "tool_use"}]}, {"role": "tool", "content": "x"}],
)
def test_coerce_errors(bad):
    with pytest.raises(InvalidMessageError):
        coerce_message(bad)


def test_coerce_messages_forms():
    assert len(coerce_messages("hi")) == 1
    assert len(coerce_messages(("user", "hi"))) == 1
    assert len(coerce_messages((user("a"), assistant("b")))) == 2
    assert len(coerce_messages([("user", "a"), "b", {"role": "assistant", "content": "c"}])) == 3
    with pytest.raises(InvalidMessageError):
        coerce_messages(5)  # type: ignore[arg-type]


# ------------------------------------------------------------ conversations
def _tool_turn():
    call = ToolCall(name="f", id="c1")
    return [user("go"), assistant(tool_calls=[call]), call.respond("done"), assistant("finished")]


def test_valid_conversation():
    assert len(validate_conversation([system("s")] + _tool_turn())) == 5


def test_parallel_tool_calls():
    a, b = ToolCall(name="f", id="1"), ToolCall(name="g", id="2")
    validate_conversation([user("x"), assistant(tool_calls=[a, b]), b.respond(1), a.respond(2)])


@pytest.mark.parametrize(
    "build,match",
    [
        (lambda: [], "empty"),
        (lambda: _tool_turn()[:2], "without results"),
        (lambda: [user("x"), tool_result("zzz", "r")], "unknown"),
        (lambda: [user("x"), assistant(tool_calls=[ToolCall(name="f", id="1")]), user("interrupt")], "must precede"),
        (lambda: _tool_turn()[:3] + [tool_result("c1", "dup")], "unknown or already"),
        (lambda: [user("")], "empty"),
        (lambda: [system(""), user("x")], "empty"),
        (lambda: [user("x"), assistant()], "empty"),
    ],
)
def test_invalid_conversations(build, match):
    with pytest.raises(ConversationError, match=match):
        validate_conversation(build())


def test_validation_options():
    pending = _tool_turn()[:2]
    assert validate_conversation(pending, allow_pending_tool_calls=True)
    assert validate_conversation([user("")], allow_empty_messages=True)


def test_split_system_messages():
    ins, rest = split_system_messages([system("a"), developer("b"), user("c")])
    assert len(ins) == 2 and len(rest) == 1


# ------------------------------------------------------------ serialisation
def test_round_trip_lossless():
    call = ToolCall.from_arguments("f", '{"a": null, "metadata": {}}', id="c1", provider_data={"x": {"y": None}})
    msgs = [
        system("s"),
        user("look", IMG, ImagePart.from_bytes(b"123", media_type="image/png")),
        assistant(ReasoningPart(text="t", signature="sig"), "ans", tool_calls=[call], refusal="no"),
        call.respond({"k": [1, 2]}),
        ToolCall.from_arguments("bad", "{oops", id="c9"),
    ][:4]
    dicts = messages_to_dicts(msgs)
    json.dumps(dicts)
    assert messages_from_dicts(dicts) == msgs
    assert dicts[2]["tool_calls"][0]["arguments"] == {"a": None, "metadata": {}}
    assert "metadata" not in dicts[0]


def test_parse_error_survives_round_trip():
    a = assistant(tool_calls=[ToolCall.from_arguments("f", "{oops", id="c")])
    back = coerce_message(message_to_dict(a))
    assert isinstance(back, AIMessage)
    assert back.tool_calls[0].parse_error and back.tool_calls[0].raw_arguments == "{oops"


def test_json_round_trip_via_model():
    m = user("hi", IMG)
    assert HumanMessage.from_json(m.to_json()) == m


def test_pickle_copy_and_repr():
    big = user(ImagePart.from_bytes(b"x" * 2_000_000, media_type="image/png"))
    assert len(repr(big)) < 800
    for m in (user("a", IMG), assistant("b", tool_calls=[ToolCall(name="f", id="1")]), system("s")):
        assert pickle.loads(pickle.dumps(m)) == m and copy.deepcopy(m) == m


def test_format_messages_never_leaks_base64():
    img = ImagePart.from_bytes(b"secret-bytes", media_type="image/png")
    text = format_messages([system("S"), user("look", img), assistant("ok", tool_calls=[ToolCall(name="f", id="1", arguments={"a": 1})])])
    assert "c2VjcmV0" not in text and "image: image/png" in text and "-> f(a=1) [1]" in text
    assert format_messages("x" * 20, max_chars=5).endswith("[+15 chars]")