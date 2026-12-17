"""A token limit spent before the answer began must be explained, not returned as a silent empty string."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import BaseModel

import orqestra as oq
from orqestra.testing import FakeProvider, Reply

THOUGHT = oq.Usage(input_tokens=10, output_tokens=50, reasoning_tokens=50)


class City(BaseModel):
    name: str


def build(*replies: Any) -> oq.LLM:
    return oq.LLM("fake:m", providers={"fake": FakeProvider(list(replies))}, settings=oq.Settings())


def ask(llm: oq.LLM, how: str, **options: Any) -> oq.ChatResponse:
    return llm.stream("my private question", **options).collect() if how == "stream" else llm.chat("my private question", **options)


both = pytest.mark.parametrize("how", ["chat", "stream"])


@both
def test_all_tokens_spent_on_thinking_is_explained(how: str, caplog: pytest.LogCaptureFixture) -> None:
    response = ask(build(Reply("", finish_reason="length", usage=THOUGHT)), how, max_tokens=50)
    (record,) = caplog.records

    assert response.text == "" and response.is_truncated  # the response itself is unchanged
    assert (record.name, record.levelno) == ("orqestra.llm", logging.WARNING)
    assert "fake:m returned no answer" in record.message
    assert "50 of 50 output tokens on thinking" in record.message and "max_tokens (now 50)" in record.message
    assert "private" not in record.message


def test_unknown_thinking_and_no_explicit_limit_still_make_sense(caplog: pytest.LogCaptureFixture) -> None:
    build(Reply("", finish_reason="length", usage=oq.Usage(input_tokens=1, output_tokens=9))).chat("x")

    assert "before writing any text. Raise max_tokens" in caplog.text and "thinking" not in caplog.text


@both
@pytest.mark.parametrize(
    "reply",
    [
        Reply("a normal answer", usage=THOUGHT),
        Reply("cut in the mid", finish_reason="length", usage=THOUGHT),
        Reply("", finish_reason="stop"),
        Reply.tool("lookup", id="1"),
    ],
    ids=["normal", "partly written", "empty by choice", "tool call"],
)
def test_no_false_alarm(how: str, reply: Reply, caplog: pytest.LogCaptureFixture) -> None:
    ask(build(reply), how)

    assert not caplog.records


@both
@pytest.mark.parametrize("wanted", [City, {"type": "regex", "pattern": "yes|no"}], ids=["schema", "regex"])
def test_typed_output_raises_the_same_explanation_without_a_second_warning(
    how: str, wanted: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(oq.StructuredOutputError, match="50 of 50 output tokens on thinking"):
        ask(build(Reply("", finish_reason="length", usage=THOUGHT)), how, response_format=wanted, max_tokens=50)

    assert not caplog.records


def test_a_tool_loop_explains_it_too(caplog: pytest.LogCaptureFixture) -> None:
    oq.ToolLoop(build(Reply("", finish_reason="length", usage=THOUGHT)), []).run("x", max_tokens=50)

    assert "returned no answer" in caplog.text
