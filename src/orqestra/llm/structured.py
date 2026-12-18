# src/orqestra/llm/structured.py
"""Turn a model's JSON answer into the object the caller asked for.

Strict structured-output mode (OpenAI, Together ...) makes every field required and
optional ones nullable, so a model may answer ``null`` for a field that has a
default. Before validating into a Pydantic class those nulls are removed again, so
defaults apply.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from orqestra.core.errors import StructuredOutputError
from orqestra.core.typed_output import describe_type, validate_structured

__all__ = ["parse_structured"]

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parse_structured(
    text: str,
    *,
    schema: dict[str, Any] | None = None,
    model: Any = None,
    truncated: bool = False,
) -> Any:
    """Parse ``text`` as JSON, drop nulls the schema did not ask for, and validate into ``model``.

    ``model`` is any structured-output type (see ``orqestra.core.typed_output``): a Pydantic class,
    ``@dataclass``, ``TypedDict``, ``NamedTuple``, ``Enum``, ``list[Model]`` ... Returns an instance of it,
    or the parsed JSON when ``model`` is ``None``.

    Raises:
        StructuredOutputError: Empty, truncated or invalid JSON, or the data does not fit ``model``.
    """
    if truncated:
        raise StructuredOutputError("The model's answer was cut off before the JSON was complete (raise max_tokens).", text=text)

    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    payload = fenced.group(1) if fenced else stripped

    if not payload:
        raise StructuredOutputError("The model returned no text to parse as JSON.", text=text)

    try:
        data = json.loads(payload)
    except ValueError as exc:
        raise StructuredOutputError(f"The model's answer is not valid JSON: {exc}", text=text, raw_error=exc) from exc

    if schema is not None:
        data = _drop_unrequested_nulls(data, schema)

    if model is None:
        return data

    name = describe_type(model)

    try:
        return model.model_validate(data) if isinstance(model, type) and issubclass(model, BaseModel) else validate_structured(model, data)
    except ValidationError as exc:
        raise StructuredOutputError(f"The model's JSON does not match {name}: {_problems(exc)}", text=text, raw_error=exc) from exc
    except ValueError as exc:
        raise StructuredOutputError(f"The model's JSON does not match {name}: {exc}", text=text, raw_error=exc) from exc


def _problems(error: ValidationError, limit: int = 3) -> str:
    """``'items': Field required; 'total_ngn': Input should be a valid integer`` (the first few, with where they are)."""
    parts = []

    for item in error.errors()[:limit]:
        where = ".".join(str(step) for step in item.get("loc", ()))
        parts.append(f"'{where}': {item['msg']}" if where else item["msg"])

    more = error.error_count() - limit

    return "; ".join(parts) + (f"; and {more} more" if more > 0 else "")


def _allows_null(schema: dict[str, Any]) -> bool:
    kind = schema.get("type")

    if kind == "null" or (isinstance(kind, list) and "null" in kind):
        return True

    return any(isinstance(option, dict) and _allows_null(option) for option in schema.get("anyOf", []))


def _drop_unrequested_nulls(data: Any, schema: dict[str, Any]) -> Any:
    options = [o for o in schema.get("anyOf", []) if isinstance(o, dict) and o.get("type") != "null"]

    if options and not schema.get("properties"):
        for option in options:
            if (option.get("type") == "object" and isinstance(data, dict)) or (option.get("type") == "array" and isinstance(data, list)):
                return _drop_unrequested_nulls(data, option)

        return data

    if isinstance(data, dict) and isinstance(schema.get("properties"), dict):
        required = set(schema.get("required", []))
        out: dict[str, Any] = {}

        for key, value in data.items():
            prop = schema["properties"].get(key)

            if not isinstance(prop, dict):
                out[key] = value
            elif value is None and key not in required and not _allows_null(prop):
                continue
            else:
                out[key] = _drop_unrequested_nulls(value, prop)

        return out

    if isinstance(data, list) and isinstance(schema.get("items"), dict):
        return [_drop_unrequested_nulls(item, schema["items"]) for item in data]

    return data
