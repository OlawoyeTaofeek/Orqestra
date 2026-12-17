# src/orqestra/core/typed_output.py
"""Python types as structured-output targets.

``response_format=`` accepts a Pydantic class, and also any type Pydantic can describe and validate:

* ``@dataclass`` classes, ``TypedDict``, ``NamedTuple``
* ``Enum`` and ``Literal[...]``
* generics such as ``list[Person]``, ``dict[str, int]``, ``Optional[...]`` and unions
* ``int``, ``float`` and ``bool``

The model's JSON is validated *into that type*: a dataclass comes back as a dataclass instance, a
``list[Person]`` as a list of ``Person``, an ``Enum`` as a member.

Providers' strict mode wants an *object* at the top of the schema. For anything that is not an object
(a list, an Enum, an int ...) the schema is wrapped as ``{"result": <schema>}`` and unwrapped again when the
answer is parsed, so callers never see the wrapper (see ``is_wrapped``).

On Python before 3.12 Pydantic needs ``typing_extensions.TypedDict`` rather than ``typing.TypedDict``;
a clear error says so.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import types
from typing import Annotated, Any, Literal, Union, get_origin, get_type_hints

from pydantic import BaseModel, TypeAdapter, create_model
from pydantic.errors import PydanticUserError
from pydantic_core import to_jsonable_python
from typing_extensions import is_typeddict

from orqestra.core.jsonschema import simplify_schema

__all__ = [
    "WRAPPER_KEY",
    "describe_type",
    "is_structured_type",
    "is_wrapped",
    "structured_schema",
    "to_jsonable",
    "unwrap",
    "validate_structured",
]

WRAPPER_KEY = "result"
_GENERIC_ORIGINS = (list, dict, set, frozenset, tuple, Literal, Union, Annotated, types.UnionType)
SUPPORTED = "a Pydantic class, @dataclass, TypedDict, NamedTuple, Enum, Literal, a generic such as list[Model], or int/float/bool"


def is_structured_type(value: Any) -> bool:
    """True when ``value`` is a Python type that can be a structured-output target.

    Strings, dicts, ``None`` and ``ResponseFormat`` objects are *not* types in this sense:
    ``response_format`` handles them itself.
    """
    if isinstance(value, type):
        return (
            issubclass(value, BaseModel)
            or dataclasses.is_dataclass(value)
            or is_typeddict(value)
            or _is_namedtuple(value)
            or issubclass(value, enum.Enum)
            or value in (int, float, bool)
        )

    return get_origin(value) in _GENERIC_ORIGINS


def _is_namedtuple(target: Any) -> bool:
    return isinstance(target, type) and issubclass(target, tuple) and hasattr(target, "_fields")


@functools.cache
def _namedtuple_model(target: Any) -> type[BaseModel]:
    """A Pydantic model with a ``NamedTuple``'s fields, so it is described and read as an object, not an array."""
    hints = get_type_hints(target)
    defaults = getattr(target, "_field_defaults", {})
    fields: dict[str, Any] = {name: (hints.get(name, Any), defaults.get(name, ...)) for name in target._fields}

    return create_model(target.__name__, __doc__=target.__doc__, **fields)


def _adapter(target: Any) -> TypeAdapter[Any]:
    try:
        return TypeAdapter(target)
    except PydanticUserError as exc:
        if "typing_extensions.TypedDict" in str(exc):
            raise ValueError(
                f"{describe_type(target)} is a typing.TypedDict, which Pydantic cannot read on Python before 3.12. "
                "Import TypedDict from typing_extensions instead."
            ) from exc

        raise ValueError(f"{describe_type(target)} cannot be used as a response_format: {exc}") from exc


def describe_type(target: Any) -> str:
    """A readable name for ``target`` (``Person``, ``list[Person]``)."""
    return getattr(target, "__name__", None) or str(target).replace("typing.", "")


def _raw_schema(target: Any) -> dict[str, Any]:
    if _is_namedtuple(target):
        return simplify_schema(_namedtuple_model(target).model_json_schema())

    return simplify_schema(_adapter(target).json_schema())


def structured_schema(target: Any) -> dict[str, Any]:
    """The JSON schema for ``target``, wrapped as ``{"result": ...}`` when it is not an object."""
    schema = _raw_schema(target)

    if schema.get("type") == "object" and "properties" in schema:
        return schema

    return {
        "type": "object",
        "properties": {WRAPPER_KEY: schema},
        "required": [WRAPPER_KEY],
        "additionalProperties": False,
    }


def is_wrapped(target: Any) -> bool:
    """True when ``structured_schema(target)`` adds the ``{"result": ...}`` wrapper."""
    schema = _raw_schema(target)

    return not (schema.get("type") == "object" and "properties" in schema)


def unwrap(target: Any, data: Any) -> Any:
    """Take the value out of the wrapper (a no-op for targets that are not wrapped).

    Raises:
        ValueError: The answer is not an object with a ``result`` key.
    """
    if not is_wrapped(target):
        return data

    if not isinstance(data, dict) or WRAPPER_KEY not in data:
        raise ValueError(f'expected an object like {{"{WRAPPER_KEY}": ...}}')

    return data[WRAPPER_KEY]


def validate_structured(target: Any, data: Any) -> Any:
    """Validate parsed JSON ``data`` into ``target`` (unwrapping first when needed).

    Raises:
        pydantic.ValidationError: ``data`` does not fit ``target``.
        ValueError: The wrapper is missing.
    """
    value = unwrap(target, data)

    if _is_namedtuple(target):
        checked = _namedtuple_model(target).model_validate(value)

        return target(**{name: getattr(checked, name) for name in target._fields})

    return _adapter(target).validate_python(value)


def to_jsonable(value: Any) -> Any:
    """``value`` as plain JSON data: dicts, lists, strings, numbers, booleans, ``None``.

    Handles Pydantic objects, dataclasses, ``NamedTuple`` (as a dict of its fields), Enums, dates and decimals.
    """
    if _is_namedtuple(type(value)):
        return {name: to_jsonable(getattr(value, name)) for name in value._fields}

    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(item) for item in value]

    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}

    return to_jsonable_python(value)
