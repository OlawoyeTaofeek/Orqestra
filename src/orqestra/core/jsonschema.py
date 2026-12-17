"""JSON-schema helpers shared by tools and structured output.

``simplify_schema`` makes a Pydantic schema compact and portable (no titles, no
``$ref`` where avoidable). ``to_strict_schema`` rewrites it for providers' strict
structured mode. Both live in ``core`` because ``ResponseFormat`` and tool schemas
need them and ``core`` may not import from ``tools``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["simplify_schema", "to_strict_schema"]


_LITERAL_KEYS = frozenset({"default", "enum", "const", "examples", "example"})
_NAME_MAP_KEYS = frozenset({"properties", "$defs", "definitions", "patternProperties"})


def _strip_titles(node: Any) -> Any:
    if isinstance(node, list):
        return [_strip_titles(item) for item in node]

    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}

    for key, value in node.items():
        if key == "title":
            continue

        if key in _LITERAL_KEYS:
            out[key] = value
        elif key in _NAME_MAP_KEYS and isinstance(value, dict):
            out[key] = {name: _strip_titles(item) for name, item in value.items()}
        else:
            out[key] = _strip_titles(value)

    return out


def _inline(node: Any, defs: Mapping[str, Any], stack: tuple[str, ...], used: set[str]) -> Any:
    if isinstance(node, list):
        return [_inline(item, defs, stack, used) for item in node]

    if not isinstance(node, dict):
        return node

    ref = node.get("$ref")

    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        name = ref[len("#/$defs/") :]

        if name in stack or name not in defs:  # recursive type: leave the reference
            used.add(name)

            return dict(node)

        target = _inline(defs[name], defs, (*stack, name), used)
        extras = {k: _inline(v, defs, stack, used) for k, v in node.items() if k != "$ref"}

        return {**target, **extras} if isinstance(target, dict) else target

    out: dict[str, Any] = {}

    for key, value in node.items():
        if key in _LITERAL_KEYS:
            out[key] = value
        elif key in _NAME_MAP_KEYS and isinstance(value, dict) and key != "$defs":
            out[key] = {name: _inline(item, defs, stack, used) for name, item in value.items()}
        elif key == "$defs":
            continue
        else:
            out[key] = _inline(value, defs, stack, used)

    return out


def simplify_schema(schema: Mapping[str, Any], *, inline_refs: bool = True) -> dict[str, Any]:
    """Make a Pydantic JSON schema compact and portable.

    * Removes the auto-generated ``title`` keys.
    * Inlines ``$ref`` / ``$defs`` so providers that reject references (Gemini, many
      OpenAI-compatible servers) accept it. A genuinely recursive type keeps its
      reference and the ``$defs`` it needs.
    """
    cleaned = _strip_titles(dict(schema))

    if not inline_refs:
        return cleaned  # type: ignore[no-any-return]

    defs = cleaned.get("$defs", {})
    used: set[str] = set()
    result = _inline({k: v for k, v in cleaned.items()}, defs, (), used)

    if used:
        result["$defs"] = {name: _inline_defs_entry(defs[name], defs, name, used) for name in used if name in defs}

    return result  # type: ignore[no-any-return]


def _inline_defs_entry(entry: Any, defs: Mapping[str, Any], name: str, used: set[str]) -> Any:
    return _inline(entry, defs, (name,), used)


def to_strict_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite a schema for providers' *strict* structured mode (for example OpenAI ``strict: true``).

    Every object gets ``additionalProperties: false`` and lists *all* its properties
    as required. A property that was optional becomes nullable instead (the model
    sends ``null`` for "not given"), and ``default`` values are dropped, which strict
    mode does not allow.
    """

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]

        if not isinstance(node, dict):
            return node

        out: dict[str, Any] = {}

        for key, value in node.items():
            if key in _LITERAL_KEYS and key != "default":
                out[key] = value
            elif key == "default":
                continue
            elif key in _NAME_MAP_KEYS and isinstance(value, dict):
                out[key] = {name: walk(item) for name, item in value.items()}
            else:
                out[key] = walk(value)

        properties = out.get("properties")

        if out.get("type") == "object" and isinstance(properties, dict):
            required = set(node.get("required", []))

            for name, prop in list(properties.items()):
                if name not in required and not _is_nullable(prop):
                    properties[name] = {"anyOf": [prop, {"type": "null"}]}

            out["required"] = list(properties)
            out["additionalProperties"] = False

        return out

    return walk(dict(schema))  # type: ignore[no-any-return]


def _is_nullable(prop: Any) -> bool:
    if not isinstance(prop, dict):
        return False

    if prop.get("type") == "null":
        return True

    kind = prop.get("type")

    if isinstance(kind, list) and "null" in kind:
        return True

    return any(isinstance(option, dict) and option.get("type") == "null" for option in prop.get("anyOf", []))