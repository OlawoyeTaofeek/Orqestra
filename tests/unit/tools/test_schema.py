# tests/unit/tools/test_schema.py
"""Tests for orqestra.tools.schema."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field

from orqestra.core.errors import ToolArgumentsError, ToolDefinitionError
from orqestra.core.protocols import ToolContext
from orqestra.tools.schema import (
    ToolSchema,
    build_tool_schema,
    build_tool_schema_from_model,
    parse_docstring,
    simplify_schema,
    to_strict_schema,
)


class Color(Enum):
    RED = "red"
    BLUE = "blue"


class Address(BaseModel):
    street: str
    city: str = "Lagos"


@dataclass
class Point:
    x: int
    y: int


class Node(BaseModel):
    value: int
    children: list[Node] = []


class Opaque:
    def __init__(self) -> None:
        self.lock = object()


def weather(city: str, unit: Literal["c", "f"] = "c", days: int = 1) -> str:
    """Current weather for a city.

    Works for any city
    in Nigeria.

    Args:
        city: City name,
            for example "Lagos".
        unit (str): Temperature unit.

    Returns:
        A sentence.
    """
    return f"{city}-{unit}-{days}"


class TestDocstrings:
    def test_google(self) -> None:
        doc = parse_docstring(weather.__doc__)
        assert doc.summary == "Current weather for a city."
        assert doc.description == "Current weather for a city.\n\nWorks for any city in Nigeria."
        assert doc.param("city") == 'City name, for example "Lagos".'
        assert doc.param("unit") == "Temperature unit."
        assert doc.param("days") is None

    def test_numpy(self) -> None:
        doc = parse_docstring(
            """Add numbers.

            Parameters
            ----------
            a : int
                First number.
            b : int
                Second
                number.

            Returns
            -------
            int
            """
        )
        assert doc.description == "Add numbers." and doc.params == {"a": "First number.", "b": "Second number."}

    def test_rest(self) -> None:
        doc = parse_docstring(
            """Send it.

            :param to: Recipient,
                full name.
            :type to: str
            :param int count: How many.
            :returns: nothing
            """
        )
        assert doc.description == "Send it." and doc.params == {"to": "Recipient, full name.", "count": "How many."}

    def test_empty_and_plain(self) -> None:
        assert parse_docstring(None).description == "" and parse_docstring("   ").params is None
        plain = parse_docstring("Just text\nover two lines.")
        assert plain.description == "Just text over two lines." and not plain.params

    def test_other_sections_do_not_leak(self) -> None:
        doc = parse_docstring("Do it.\n\nExample:\n    run(x)\n\nArgs:\n    x: the x\n\nRaises:\n    ValueError: bad")
        assert doc.description == "Do it." and doc.params == {"x": "the x"}


class TestBuild:
    def test_basic_schema(self) -> None:
        schema = build_tool_schema(weather)
        assert schema.name == "weather" and schema.description.startswith("Current weather")
        props = schema.parameters["properties"]
        assert props["city"] == {"type": "string", "description": 'City name, for example "Lagos".'}
        assert props["unit"]["enum"] == ["c", "f"] and props["unit"]["default"] == "c"
        assert props["days"] == {"type": "integer", "default": 1}
        assert schema.parameters["required"] == ["city"]
        assert schema.parameters["type"] == "object" and schema.parameters["additionalProperties"] is False
        assert "title" not in str(schema.parameters)

    def test_spec(self) -> None:
        spec = build_tool_schema(weather).spec()
        assert spec.name == "weather" and spec.parameters["required"] == ["city"] and spec.strict is None
        assert build_tool_schema(weather, strict=True).spec().strict is True

    def test_overrides(self) -> None:
        schema = build_tool_schema(weather, name="get-weather", description="Custom.")
        assert schema.name == "get-weather" and schema.description == "Custom."

    def test_no_arguments(self) -> None:
        def ping() -> str:
            """Ping."""
            return "pong"

        schema = build_tool_schema(ping)
        assert schema.parameters["properties"] == {} and schema.validate(None) == {}

    def test_types(self) -> None:
        def f(
            tags: list[str],
            opt: int | None = None,
            either: int | str = 1,
            color: Color = Color.RED,
            addr: Address | None = None,
            mapping: dict[str, float] | None = None,
        ) -> None: ...

        props = build_tool_schema(f).parameters["properties"]
        assert props["tags"] == {"type": "array", "items": {"type": "string"}}
        assert {"type": "null"} in props["opt"]["anyOf"]
        assert props["color"]["enum"] == ["red", "blue"] and "$ref" not in str(props)
        assert props["addr"]["anyOf"][0]["properties"]["street"] == {"type": "string"}

    def test_annotated_description_beats_docstring(self) -> None:
        def f(x: Annotated[int, Field(description="from field", ge=0)], y: int) -> None:
            """Do.

            Args:
                x: from docstring
                y: y docs
            """

        props = build_tool_schema(f).parameters["properties"]
        assert props["x"]["description"] == "from field" and props["x"]["minimum"] == 0
        assert props["y"]["description"] == "y docs"

    def test_dataclass_param(self) -> None:
        def f(p: Point) -> None: ...

        schema = build_tool_schema(f)
        assert schema.validate({"p": {"x": 1, "y": 2}})["p"] == Point(1, 2)

    def test_async_method_and_partial(self) -> None:
        class Service:
            async def lookup(self, key: str) -> str:
                """Look up a key."""
                return key

        assert build_tool_schema(Service().lookup).parameter_names == ("key",)

        def add(a: int, b: int) -> int:
            return a + b

        partial = build_tool_schema(functools.partial(add, 1))
        assert partial.parameter_names == ("b",) and partial.name == "add"

    def test_parameter_names_that_shadow_pydantic_attributes(self) -> None:
        def f(schema: str, json: int, copy: bool = False) -> None: ...

        schema = build_tool_schema(f)
        assert set(schema.parameters["properties"]) == {"schema", "json", "copy"}
        assert schema.validate({"schema": "s", "json": "2"}) == {"schema": "s", "json": 2, "copy": False}

    def test_recursive_type_keeps_reference(self) -> None:
        def f(root: Node) -> None: ...

        schema = build_tool_schema(f)
        assert "$defs" in schema.parameters and "Node" in schema.parameters["$defs"]
        assert schema.validate({"root": {"value": 1, "children": [{"value": 2}]}})["root"].children[0].value == 2


class TestContext:
    def test_context_hidden_and_injected(self) -> None:
        def f(q: str, ctx: ToolContext | None = None) -> str:
            return q

        schema = build_tool_schema(f)
        assert schema.parameter_names == ("q",) and "ctx" not in schema.parameters["properties"]
        assert schema.context_param == "ctx"
        sentinel: Any = object()
        assert schema.bind({"q": "x"}, sentinel) == {"q": "x", "ctx": sentinel}
        assert schema.validate({"q": "x"}) == {"q": "x"}

    def test_only_one_context(self) -> None:
        def f(a: ToolContext, b: ToolContext) -> None: ...

        with pytest.raises(ToolDefinitionError, match="only one"):
            build_tool_schema(f)


class TestDefinitionErrors:
    def test_missing_hint(self) -> None:
        def f(x) -> None: ...  # type: ignore[no-untyped-def]

        with pytest.raises(ToolDefinitionError) as info:
            build_tool_schema(f)
        assert info.value.parameter == "x" and info.value.tool_name == "f" and "type hint" in info.value.message

    def test_varargs_and_positional_only(self) -> None:
        def a(*args: int) -> None: ...

        def b(**kwargs: int) -> None: ...

        def c(x: int, /) -> None: ...

        for fn in (a, b, c):
            with pytest.raises(ToolDefinitionError):
                build_tool_schema(fn)

    def test_unusable_type(self) -> None:
        def f(x: Opaque) -> None: ...

        with pytest.raises(ToolDefinitionError) as info:
            build_tool_schema(f)
        assert info.value.parameter == "x"

    def test_names(self) -> None:
        with pytest.raises(ToolDefinitionError, match="no usable name"):
            build_tool_schema(lambda x: x)
        with pytest.raises(ToolDefinitionError, match="Invalid tool name"):
            build_tool_schema(weather, name="has space")
        assert build_tool_schema(lambda: 1, name="one").name == "one"

    def test_not_callable(self) -> None:
        with pytest.raises(ToolDefinitionError):
            build_tool_schema(42)  # type: ignore[arg-type]

    def test_unresolvable_hint(self) -> None:
        def f(x: DoesNotExist) -> None: ...  # type: ignore[name-defined]  # noqa: F821

        with pytest.raises(ToolDefinitionError, match="type hints"):
            build_tool_schema(f)


class TestValidate:
    def schema(self) -> ToolSchema:
        return build_tool_schema(weather)

    def test_coercion_and_defaults(self) -> None:
        assert self.schema().validate({"city": "Abuja", "days": "3"}) == {"city": "Abuja", "unit": "c", "days": 3}

    def test_nested_and_enum_instances(self) -> None:
        def f(color: Color, addr: Address) -> None: ...

        out = build_tool_schema(f).validate({"color": "blue", "addr": {"street": "1 Main"}})
        assert out["color"] is Color.BLUE and out["addr"] == Address(street="1 Main")

    def test_every_problem_listed_without_values(self) -> None:
        with pytest.raises(ToolArgumentsError) as info:
            self.schema().validate({"days": "secret-token", "bogus": 1})
        text = info.value.message
        assert "city: required argument is missing" in text
        assert "days:" in text and "bogus: unknown argument (this tool accepts: city, unit, days)" in text
        assert "secret-token" not in text and info.value.tool_name == "weather"

    def test_literal_violation(self) -> None:
        with pytest.raises(ToolArgumentsError, match="unit"):
            self.schema().validate({"city": "x", "unit": "k"})

    def test_non_mapping(self) -> None:
        with pytest.raises(ToolArgumentsError, match="JSON object"):
            self.schema().validate(["x"])  # type: ignore[arg-type]

    def test_allow_extra(self) -> None:
        schema = build_tool_schema(weather, allow_extra=True)
        assert schema.validate({"city": "x", "bogus": 1}) == {"city": "x", "unit": "c", "days": 1}

    def test_validated_kwargs_call_the_function(self) -> None:
        assert weather(**self.schema().validate({"city": "Kano", "unit": "f"})) == "Kano-f-1"


class TestStrict:
    def test_all_required_and_nullable(self) -> None:
        schema = build_tool_schema(weather, strict=True)
        params = schema.parameters
        assert params["required"] == ["city", "unit", "days"] and params["additionalProperties"] is False
        assert {"type": "null"} in params["properties"]["unit"]["anyOf"]
        assert "default" not in str(params)
        assert params["properties"]["city"]["type"] == "string"

    def test_nested_objects_are_strict_too(self) -> None:
        def f(addr: Address) -> None: ...

        nested = build_tool_schema(f, strict=True).parameters["properties"]["addr"]
        assert nested["required"] == ["street", "city"] and nested["additionalProperties"] is False

    def test_input_not_modified(self) -> None:
        raw = {"type": "object", "properties": {"a": {"type": "string", "default": "x"}}}
        to_strict_schema(raw)
        assert raw["properties"]["a"]["default"] == "x"


class TestFromModel:
    def test_model_schema_and_validation(self) -> None:
        class Search(BaseModel):
            """Search the knowledge base."""

            query: str = Field(description="What to look for.")
            limit: int = Field(default=5, ge=1, le=20)

        schema = build_tool_schema_from_model(Search, name="search")
        assert schema.name == "search" and schema.description == "Search the knowledge base."
        assert schema.parameters["properties"]["query"]["description"] == "What to look for."
        assert schema.validate({"query": "x", "limit": "7"}) == {"query": "x", "limit": 7}
        with pytest.raises(ToolArgumentsError):
            schema.validate({"query": "x", "limit": 99})

    def test_name_defaults_to_class(self) -> None:
        class Ping(BaseModel):
            pass

        assert build_tool_schema_from_model(Ping).name == "Ping"


class TestSimplify:
    def test_titles_removed_but_property_named_title_kept(self) -> None:
        out = simplify_schema(
            {"title": "T", "type": "object", "properties": {"title": {"title": "Title", "type": "string"}}}
        )
        assert out == {"type": "object", "properties": {"title": {"type": "string"}}}

    def test_refs_inlined_and_literals_untouched(self) -> None:
        out = simplify_schema(
            {
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/A", "description": "mine"}, "b": {"enum": ["title"], "default": "title"}},
                "$defs": {"A": {"type": "string", "title": "A"}},
            }
        )
        assert out["properties"]["a"] == {"type": "string", "description": "mine"}
        assert out["properties"]["b"] == {"enum": ["title"], "default": "title"} and "$defs" not in out

    def test_keep_refs(self) -> None:
        raw = {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "$defs": {"A": {"type": "string"}}}
        assert simplify_schema(raw, inline_refs=False)["properties"]["a"] == {"$ref": "#/$defs/A"}
