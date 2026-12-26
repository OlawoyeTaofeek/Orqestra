# tests/unit/core/test_message_content_typing.py
"""An assistant message always holds a list of blocks, and every block has a ``text``: so ``content[0].text`` type-checks."""

from __future__ import annotations

from orqestra.core.blocks import ImagePart, ProviderPart, ReasoningPart, TextPart
from orqestra.core.messages import AIMessage, HumanMessage
from orqestra.llm import LLM
from orqestra.testing import FakeProvider


def test_an_assistant_string_becomes_one_text_block() -> None:
    message = AIMessage("hello")

    assert message.content == [TextPart(text="hello")] and message.text == "hello" and str(message) == "hello"


def test_empty_assistant_content_is_an_empty_list() -> None:
    assert AIMessage("").content == [] and AIMessage().content == [] and AIMessage(None).is_empty  # type: ignore[arg-type]


def test_a_response_message_content_is_indexable_and_typed() -> None:
    response = LLM("fake:m", providers={"fake": FakeProvider(["Lagos"])}).chat("where?")

    assert response.message.content[0].text == "Lagos"


def test_every_block_has_a_text_that_is_empty_unless_it_carries_text() -> None:
    assert ImagePart.from_url("http://x/y.png").text == ""
    assert ProviderPart(provider="p", kind="k").text == ""
    assert ReasoningPart(text="thinking").text == "thinking" and TextPart(text="a").text == "a"


def test_the_message_roundtrips_through_json() -> None:
    message = AIMessage([ReasoningPart(text="hmm"), TextPart(text="Abuja")])

    assert AIMessage.model_validate_json(message.model_dump_json()) == message


def test_user_messages_keep_the_string_shorthand() -> None:
    assert HumanMessage("hi").content == "hi"
