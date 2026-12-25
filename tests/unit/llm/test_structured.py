# tests/unit/llm/test_structured.py
"""Tests for orqestra.llm.structured."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from orqestra.core.errors import StructuredOutputError
from orqestra.core.types import ResponseFormat
from orqestra.llm.structured import parse_structured


class Address(BaseModel):
    city: str
    zip: str = "000"


class Person(BaseModel):
    name: str
    age: int = 0
    nickname: str | None = None
    home: Address | None = None
    tags: list[Address] = []


def schema() -> dict[str, object]:
    return ResponseFormat.from_model(Person).json_schema or {}


def test_parses_plain_json_into_model() -> None:
    person = parse_structured('{"name": "Ada", "age": 36}', schema=schema(), model=Person)

    assert person == Person(name="Ada", age=36)


def test_returns_dict_without_model() -> None:
    assert parse_structured('{"a": 1}') == {"a": 1}


def test_strips_code_fences() -> None:
    assert parse_structured('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_structured('```\n{"a": 1}\n```') == {"a": 1}


def test_drops_nulls_for_fields_with_defaults_but_keeps_nullable_ones() -> None:
    person = parse_structured('{"name": "Ada", "age": null, "nickname": null}', schema=schema(), model=Person)

    assert person.age == 0 and person.nickname is None


def test_drops_nested_nulls() -> None:
    text = '{"name": "Ada", "home": {"city": "Lagos", "zip": null}, "tags": [{"city": "A", "zip": null}]}'
    person = parse_structured(text, schema=schema(), model=Person)

    assert person.home is not None and person.home.zip == "000" and person.tags[0].zip == "000"


def test_required_null_still_fails_validation() -> None:
    with pytest.raises(StructuredOutputError, match="does not match Person"):
        parse_structured('{"name": null}', schema=schema(), model=Person)


@pytest.mark.parametrize("text", ["", "   ", "not json", '{"name": '])
def test_bad_text_raises_with_raw_text(text: str) -> None:
    with pytest.raises(StructuredOutputError) as info:
        parse_structured(text, model=Person)

    assert info.value.text == text


def test_truncated_output_has_a_clear_message() -> None:
    with pytest.raises(StructuredOutputError, match="cut off"):
        parse_structured('{"name": "Ad', model=Person, truncated=True)
