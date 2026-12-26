# tests/unit/llm/test_structured_types.py
"""``response_format=`` takes dataclasses, TypedDict, NamedTuple, Enum, list[Model] and more, not only Pydantic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, NamedTuple

import pytest
from pydantic import BaseModel
from typing_extensions import TypedDict

from orqestra.core.errors import StructuredOutputError
from orqestra.core.settings import Settings
from orqestra.core.typed_output import is_structured_type, is_wrapped, structured_schema
from orqestra.core.types import ResponseFormat
from orqestra.llm import LLM
from orqestra.llm.structured import parse_structured
from orqestra.routing import Retry
from orqestra.testing import FakeProvider


class PersonModel(BaseModel):
    name: str
    age: int = 0


@dataclass
class PersonData:
    name: str
    age: int = 0


class PersonTuple(NamedTuple):
    name: str
    age: int


class PersonDict(TypedDict):
    name: str
    age: int


class Color(Enum):
    RED = "red"
    BLUE = "blue"


TARGETS: list[Any] = [PersonModel, PersonData, PersonTuple, PersonDict, Color, Literal["a", "b"], list[PersonData], dict[str, int], int, bool]


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: getattr(t, "__name__", str(t)))
def test_every_supported_type_becomes_a_json_schema_with_an_object_at_the_top(target: Any) -> None:
    assert is_structured_type(target)

    fmt = ResponseFormat.coerce(target)

    assert fmt.type == "json_schema" and fmt.json_schema is not None and fmt.json_schema["type"] == "object"


def test_objects_are_sent_as_they_are_and_everything_else_is_wrapped_in_result() -> None:
    assert not is_wrapped(PersonData) and "name" in structured_schema(PersonData)["properties"]
    assert is_wrapped(list[PersonData]) and set(structured_schema(list[PersonData])["properties"]) == {"result"}
    assert is_wrapped(Color) and structured_schema(Color)["required"] == ["result"]


def test_other_response_formats_are_untouched() -> None:
    for value in ("json", "text", {"type": "object", "properties": {"a": {"type": "integer"}}}, None):
        assert not is_structured_type(value)

    assert ResponseFormat.coerce("json").type == "json_object"


def test_a_type_that_cannot_be_used_says_what_can() -> None:
    with pytest.raises(ValueError, match="TypedDict"):
        ResponseFormat.coerce(object())


# ------------------------------------------------------------------- parsing
CASES: list[tuple[Any, str, Any]] = [
    (PersonData, '{"name": "Ada", "age": 36}', PersonData("Ada", 36)),
    (PersonTuple, '{"name": "Ada", "age": 36}', PersonTuple("Ada", 36)),
    (PersonDict, '{"name": "Ada", "age": 36}', {"name": "Ada", "age": 36}),
    (Color, '{"result": "blue"}', Color.BLUE),
    (Literal["a", "b"], '{"result": "b"}', "b"),
    (list[PersonData], '{"result": [{"name": "Ada", "age": 1}, {"name": "Bo"}]}', [PersonData("Ada", 1), PersonData("Bo", 0)]),
    (dict[str, int], '{"result": {"x": 1}}', {"x": 1}),
    (int, '{"result": 7}', 7),
]


@pytest.mark.parametrize(("target", "text", "expected"), CASES, ids=lambda v: getattr(v, "__name__", None) or str(v)[:20])
def test_the_answer_comes_back_as_the_type_that_was_asked_for(target: Any, text: str, expected: Any) -> None:
    result = parse_structured(text, schema=ResponseFormat.coerce(target).json_schema, model=target)

    assert result == expected and type(result) is type(expected)


def test_a_fenced_answer_is_parsed_too() -> None:
    assert parse_structured('```json\n{"result": 3}\n```', model=int) == 3


@pytest.mark.parametrize(
    ("target", "text"),
    [(PersonData, '{"name": "Ada", "age": "old"}'), (Color, '{"result": "green"}'), (int, '{"value": 3}'), (list[PersonData], '{"result": 5}')],
)
def test_an_answer_that_does_not_fit_is_a_structured_output_error(target: Any, text: str) -> None:
    with pytest.raises(StructuredOutputError) as info:
        parse_structured(text, model=target)

    assert info.value.text == text


# ----------------------------------------------------------- through the LLM
def ask(target: Any, answer: str) -> Any:
    fake = FakeProvider([answer])
    llm = LLM("fake:m", settings=Settings(), providers={"fake": fake}, retry=Retry(max_attempts=1))
    response = llm.chat("who?", response_format=target)

    assert fake.requests[0].response_format.type == "json_schema"

    return response


def test_chat_returns_a_dataclass_a_namedtuple_a_typeddict_and_a_list() -> None:
    assert ask(PersonData, '{"name": "Ada", "age": 36}').parsed == PersonData("Ada", 36)
    assert ask(PersonTuple, '{"name": "Ada", "age": 36}').parsed == PersonTuple("Ada", 36)
    assert ask(PersonDict, '{"name": "Ada", "age": 36}').parsed == {"name": "Ada", "age": 36}
    assert ask(list[PersonData], '{"result": [{"name": "Ada"}]}').parsed == [PersonData("Ada", 0)]
    assert ask(Color, '{"result": "red"}').parsed is Color.RED


def test_pydantic_still_works_as_before() -> None:
    assert ask(PersonModel, '{"name": "Ada", "age": 36}').parsed == PersonModel(name="Ada", age=36)


def test_strict_mode_nulls_for_optional_fields_apply_to_dataclasses_too() -> None:
    assert ask(PersonData, '{"name": "Ada", "age": null}').parsed == PersonData("Ada", 0)


def test_parsed_json_and_to_json_give_plain_json_for_any_type() -> None:
    for target, text in ((PersonData, '{"name": "Ada", "age": 36}'), (PersonTuple, '{"name": "Ada", "age": 36}'), (PersonModel, '{"name": "Ada", "age": 36}')):
        response = ask(target, text)

        assert response.parsed_json() == {"name": "Ada", "age": 36}
        assert json.loads(response.parsed_json_text()) == {"name": "Ada", "age": 36}

    assert ask(Color, '{"result": "red"}').parsed_json() == "red"
    assert ask(list[PersonData], '{"result": [{"name": "Ada"}]}').parsed_json() == [{"name": "Ada", "age": 0}]


def test_json_mode_returns_the_parsed_json_and_text_has_no_structure() -> None:
    fake = FakeProvider(['{"a": 1}', "plain words"])
    llm = LLM("fake:m", settings=Settings(), providers={"fake": fake}, retry=Retry(max_attempts=1))
    structured = llm.chat("x", response_format="json")
    plain = llm.chat("x")

    assert structured.parsed == {"a": 1} and structured.parsed_json() == {"a": 1}
    assert plain.parsed is None and plain.parsed_json() is None and plain.parsed_json_text() == '"plain words"'


def test_to_json_can_be_indented() -> None:
    assert "\n" in ask(PersonData, '{"name": "Ada", "age": 1}').parsed_json_text(indent=2)


def test_typing_typeddict_on_old_python_gets_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic.errors import PydanticUserError

    from orqestra.core import typed_output

    def refuse(target: Any) -> Any:
        raise PydanticUserError("Please use `typing_extensions.TypedDict` instead of `typing.TypedDict` on Python < 3.12.", code=None)

    monkeypatch.setattr(typed_output, "TypeAdapter", refuse)

    with pytest.raises(ValueError, match="typing_extensions"):
        typed_output.structured_schema(PersonDict)


def test_messages_give_typed_lists_of_their_blocks() -> None:
    from orqestra.core.blocks import ImagePart, ReasoningPart, TextPart
    from orqestra.core.messages import AIMessage

    message = AIMessage([ReasoningPart(text="thinking"), TextPart(text="Lagos")])

    assert [p.text for p in message.text_parts] == ["Lagos"]
    assert [p.text for p in message.reasoning_parts] == ["thinking"] and message.images == [] and ImagePart is not None
    assert [p.text for p in AIMessage("plain").text_parts] == ["plain"]
