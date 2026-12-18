# src/orqestra/tools/schema.py
"""Turn a Python function into a tool definition the model can call.

``build_tool_schema(fn)`` reads the signature, type hints and docstring and
produces a ``ToolSchema``: the JSON schema sent to the model, plus the validator
that checks the arguments the model sends back.

    >>> def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    ...     '''Current weather for a city.
    ...
    ...     Args:
    ...         city: City name, e.g. "Lagos".
    ...         unit: Temperature unit.
    ...     '''
    >>> schema = build_tool_schema(get_weather)
    >>> schema.parameters["properties"]["city"]
    {'type': 'string', 'description': 'City name, e.g. "Lagos".'}

What is supported
-----------------
* Parameters of any type Pydantic understands: ``str``, ``int``, ``float``, ``bool``,
  ``list[...]``, ``dict[...]``, ``Optional``, unions, ``Literal``, enums, dataclasses,
  ``TypedDict`` and Pydantic models. Nested models arrive in the function as real
  model instances, enums as enum members.
* Descriptions from the docstring (Google, NumPy or reST style) or from
  ``Annotated[int, Field(description="...")]`` (the annotation wins).
* A ``ToolContext`` (or ``ToolCallContext``) parameter is *injected* at call time
  and never shown to the model.
* Sync and async functions, bound methods and ``functools.partial`` objects.

Mistakes in the definition are reported when the tool is declared, with the tool
and parameter named: a parameter without a type hint, ``*args`` / ``**kwargs``,
a positional-only parameter, a type that cannot be turned into a schema, a name
providers reject. They are never discovered in the middle of an agent run.

Arguments from the model are validated leniently (``"5"`` becomes ``5``) but
unknown arguments are refused, and the error message names every problem so the
model can repair its call (see ``ToolSchema.validate``).
"""

from __future__ import annotations

import inspect
import re
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
)
from pydantic.fields import FieldInfo

from orqestra.core.context import ToolCallContext
from orqestra.core.errors import ToolArgumentsError, ToolDefinitionError
from orqestra.core.jsonschema import simplify_schema, to_strict_schema
from orqestra.core.models import format_validation_error
from orqestra.core.protocols import ToolContext
from orqestra.core.types import ToolSpec

__all__ = [
    "ParsedDocstring",
    "ToolSchema",
    "build_tool_schema",
    "build_tool_schema_from_model",
    "parse_docstring",
    "simplify_schema",
    "to_strict_schema",
]

_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# ============================================================================
# DOCSTRINGS
# ============================================================================

_SECTION_NAMES = {
    "args", "arguments", "parameters", "params", "keyword args", "keyword arguments", "other parameters",
    "returns", "return", "yields", "yield", "raises", "raise", "examples", "example", "notes", "note",
    "see also", "warns", "warning", "warnings", "attributes", "references", "todo",
}  # fmt: skip
_PARAM_SECTIONS = {"args", "arguments", "parameters", "params", "keyword args", "keyword arguments", "other parameters"}

_GOOGLE_HEADER = re.compile(r"^([A-Za-z][A-Za-z ]*):\s*$")
_GOOGLE_ENTRY = re.compile(r"^(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_NUMPY_ENTRY = re.compile(r"^(\*{0,2}\w+)\s*(?::.*)?$")
_REST_PARAM = re.compile(r"^:param\s+(?:[^:]*?\s)?(\w+)\s*:\s*(.*)$")


@dataclass(frozen=True, slots=True)
class ParsedDocstring:
    """A docstring split into what the model needs.

    Attributes:
        summary: The first paragraph.
        description: Everything before the first section (``Args:`` ...), paragraphs
            re-flowed onto single lines.
        params: ``{name: description}`` from the parameter section.
    """

    summary: str = ""
    description: str = ""
    params: Mapping[str, str] | None = None

    def param(self, name: str) -> str | None:
        return (self.params or {}).get(name)


def _flow(lines: list[str]) -> str:
    """Join wrapped lines into paragraphs (blank line = paragraph break)."""
    paragraphs: list[str] = []
    current: list[str] = []

    for line in lines:
        if line.strip():
            current.append(line.strip())
        elif current:
            paragraphs.append(" ".join(current))
            current = []

    if current:
        paragraphs.append(" ".join(current))

    return "\n\n".join(paragraphs)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _section_at(lines: list[str], index: int) -> str | None:
    """The section name if ``lines[index]`` starts a Google or NumPy section."""
    text = lines[index].strip()
    google = _GOOGLE_HEADER.match(text)

    if google and google.group(1).lower() in _SECTION_NAMES and _indent(lines[index]) == 0:
        return google.group(1).lower()

    if (
        text.lower() in _SECTION_NAMES
        and index + 1 < len(lines)
        and re.fullmatch(r"[-=]{3,}", lines[index + 1].strip() or "x")
    ):
        return text.lower()

    return None


def parse_docstring(doc: str | None) -> ParsedDocstring:
    """Split a docstring (Google, NumPy or reST style) into summary, description and parameter docs.

    Never raises: text that matches no known style simply becomes the description.
    """
    if not doc or not doc.strip():
        return ParsedDocstring()

    lines = inspect.cleandoc(doc).splitlines()
    sections: list[tuple[str, int]] = []  # (name, header line index)

    for index in range(len(lines)):
        name = _section_at(lines, index)

        if name:
            sections.append((name, index))

    rest_start = next((i for i, line in enumerate(lines) if (line.lstrip().startswith(":") and _REST_PARAM.match(line.strip())) or re.match(r"^\s*:(returns?|raises?|rtype|type)\b", line)), None)
    ends = [index for _, index in sections]

    if rest_start is not None:
        ends.append(rest_start)

    head_end = min(ends) if ends else len(lines)
    description = _flow(lines[:head_end])
    summary = description.split("\n\n", 1)[0] if description else ""
    params: dict[str, str] = {}

    for position, (name, start) in enumerate(sections):
        if name not in _PARAM_SECTIONS:
            continue

        numpy = start + 1 < len(lines) and re.fullmatch(r"[-=]{3,}", lines[start + 1].strip() or "x") is not None
        stop = sections[position + 1][1] if position + 1 < len(sections) else len(lines)
        body = lines[start + (2 if numpy else 1) : stop]
        non_blank = [line for line in body if line.strip()]

        if not non_blank:
            continue

        base = min(_indent(line) for line in non_blank)
        entry_re = _NUMPY_ENTRY if numpy else _GOOGLE_ENTRY
        current: str | None = None
        buffer: list[str] = []

        def flush(current: str | None = None, buffer: list[str] | None = None) -> None:
            if current is not None and buffer is not None:
                params[current] = _flow(buffer)

        for line in body:
            if line.strip() and _indent(line) == base and (match := entry_re.match(line.strip())):
                flush(current, buffer)
                current = match.group(1).lstrip("*")
                buffer = [match.group(2)] if not numpy and match.group(2) else []
            elif current is not None:
                buffer.append(line)

        flush(current, buffer)

    if rest_start is not None:
        current_rest: str | None = None
        buffer_rest: list[str] = []

        for line in lines[rest_start:]:
            match = _REST_PARAM.match(line.strip())

            if match:
                if current_rest is not None:
                    params[current_rest] = _flow(buffer_rest)

                current_rest, buffer_rest = match.group(1), [match.group(2)]
            elif line.lstrip().startswith(":"):
                if current_rest is not None:
                    params[current_rest] = _flow(buffer_rest)

                current_rest = None
            elif current_rest is not None and line.strip():
                buffer_rest.append(line)

        if current_rest is not None:
            params[current_rest] = _flow(buffer_rest)

    return ParsedDocstring(summary, description, {k: v for k, v in params.items() if v})


# ============================================================================
# TOOL SCHEMA
# ============================================================================


@dataclass(frozen=True, slots=True)
class ToolSchema:
    """Everything known about a tool's inputs.

    Attributes:
        name: Tool name (letters, digits, ``_`` and ``-``; at most 64 characters).
        description: What the tool does, written for the model.
        parameters: The JSON schema (``type: object``) sent to the model.
        args_model: The Pydantic model that validates incoming arguments.
        context_param: Name of the parameter that receives the ``ToolContext``, if any.
        strict: Whether the schema was rewritten for strict structured mode.
        fields: ``{parameter name: internal model attribute}``.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    args_model: type[BaseModel]
    context_param: str | None = None
    strict: bool = False
    fields: Mapping[str, str] | None = None

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """The parameters the model supplies (the injected context is not one of them)."""
        return tuple((self.fields or {}).keys())

    def spec(self) -> ToolSpec:
        """The provider-neutral ``ToolSpec`` that rides on a ``ChatRequest``."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
            strict=True if self.strict else None,
        )

    def validate(self, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
        """Check the model's arguments and return them as keyword arguments for the function.

        Values are coerced where that is unambiguous (``"5"`` to ``5``); nested models
        and enums arrive as instances. Unknown arguments are refused.

        Raises:
            ToolArgumentsError: One or more arguments are missing, of the wrong type, or
                unknown. The message lists every problem (never the offending values), so
                it can be sent back to the model to repair the call.
        """
        if arguments is None:
            arguments = {}

        if not isinstance(arguments, Mapping):
            raise ToolArgumentsError(
                f"Arguments for tool '{self.name}' must be a JSON object, got {type(arguments).__name__}.",
                tool_name=self.name,
            )

        try:
            instance = self.args_model.model_validate(dict(arguments))
        except ValidationError as exc:
            raise ToolArgumentsError(
                f"Invalid arguments for tool '{self.name}': {self._explain(exc)}",
                tool_name=self.name,
                raw_error=exc,
            ) from exc

        return {name: getattr(instance, attr) for name, attr in (self.fields or {}).items()}

    def bind(self, arguments: Mapping[str, Any] | None, context: ToolContext | None = None) -> dict[str, Any]:
        """``validate``, then add the context under its parameter name when the function wants one."""
        kwargs = self.validate(arguments)

        if self.context_param is not None:
            kwargs[self.context_param] = context

        return kwargs

    def _explain(self, exc: ValidationError) -> str:
        expected = ", ".join(self.parameter_names) or "none"
        parts: list[str] = []

        for error in exc.errors():
            where = ".".join(str(item) for item in error["loc"])
            kind = error["type"]

            if kind == "extra_forbidden":
                parts.append(f"{where}: unknown argument (this tool accepts: {expected})")
            elif kind == "missing":
                parts.append(f"{where}: required argument is missing")
            else:
                message = error["msg"]
                message = message.removeprefix("Value error, ")
                parts.append(f"{where}: {message}" if where else message)

        return "; ".join(parts) or format_validation_error(exc)


def _unwrap(annotation: Any) -> Any:
    """Strip ``Annotated`` and ``Optional`` wrappers to find the underlying class."""
    while True:
        origin = get_origin(annotation)

        if origin is Annotated:
            annotation = get_args(annotation)[0]
        elif origin is Union or (origin is not None and getattr(origin, "__name__", "") == "UnionType"):
            options = [arg for arg in get_args(annotation) if arg is not type(None)]

            if len(options) != 1:
                return annotation

            annotation = options[0]
        else:
            return annotation


def _is_context(annotation: Any) -> bool:
    target = _unwrap(annotation)

    if target is ToolContext or get_origin(target) is ToolContext:  # ToolContext or ToolContext[Deps]
        return True

    return isinstance(target, type) and issubclass(target, ToolCallContext)


def _has_description(annotation: Any) -> bool:
    if get_origin(annotation) is not Annotated:
        return False

    return any(isinstance(meta, FieldInfo) and meta.description for meta in get_args(annotation)[1:])


def _check_name(name: str, *, hint: str = "") -> str:
    cleaned = name.strip()

    if not _NAME_RE.match(cleaned):
        raise ToolDefinitionError(
            f"Invalid tool name {cleaned!r}: use 1-64 letters, digits, underscores or hyphens.{hint}",
            tool_name=cleaned,
        )

    return cleaned


def build_tool_schema(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
    inline_refs: bool = True,
    allow_extra: bool = False,
) -> ToolSchema:
    """Build a ``ToolSchema`` from a function's signature, type hints and docstring.

    Args:
        fn: The function (sync or async), bound method or ``functools.partial``.
        name: Tool name; defaults to the function's name.
        description: Description for the model; defaults to the docstring's text before
            its first section.
        strict: Rewrite the schema for providers' strict structured mode (see
            ``to_strict_schema``).
        inline_refs: Replace ``$ref`` with the definitions themselves (see ``simplify_schema``).
        allow_extra: Ignore unknown arguments instead of refusing them.

    Raises:
        ToolDefinitionError: The function cannot be a tool (see the module docstring).
    """
    if not callable(fn):
        raise ToolDefinitionError(f"A tool must be callable, got {type(fn).__name__}.")

    target = getattr(fn, "func", fn)  # functools.partial
    raw_name: str = name or str(getattr(target, "__name__", ""))

    if not raw_name or raw_name == "<lambda>":
        raise ToolDefinitionError(
            "This function has no usable name (a lambda?). Pass name='...' to give the tool one.",
            tool_name=raw_name,
        )

    tool_name = _check_name(raw_name, hint=" Pass name='...' to choose another." if name is None else "")

    try:
        signature = inspect.signature(fn, eval_str=True)
    except (NameError, TypeError, SyntaxError) as exc:
        raise ToolDefinitionError(
            f"Tool '{tool_name}': cannot read the type hints ({exc}). Define or import every type the hints use at module level (a class defined inside a function cannot be resolved).",
            tool_name=tool_name,
        ) from exc

    doc = parse_docstring(inspect.getdoc(target))
    context_param: str | None = None
    fields: dict[str, Any] = {}
    mapping: dict[str, str] = {}

    for param in signature.parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise ToolDefinitionError(
                f"Tool '{tool_name}': '*{param.name}' is not allowed. The model sends named arguments, so list each one.",
                tool_name=tool_name,
                parameter=param.name,
            )

        if param.kind is param.POSITIONAL_ONLY:
            raise ToolDefinitionError(
                f"Tool '{tool_name}': parameter '{param.name}' is positional-only, but tools are called by name.",
                tool_name=tool_name,
                parameter=param.name,
            )

        if param.annotation is inspect.Parameter.empty:
            raise ToolDefinitionError(
                f"Tool '{tool_name}': parameter '{param.name}' needs a type hint, "
                "because the model is told its type from it.",
                tool_name=tool_name,
                parameter=param.name,
            )

        if _is_context(param.annotation):
            if context_param is not None:
                raise ToolDefinitionError(
                    f"Tool '{tool_name}': only one ToolContext parameter is allowed.",
                    tool_name=tool_name,
                    parameter=param.name,
                )

            context_param = param.name

            continue

        try:
            TypeAdapter(param.annotation)
        except Exception as exc:  # pydantic raises several error types for unusable hints
            raise ToolDefinitionError(
                f"Tool '{tool_name}': the type of parameter '{param.name}' cannot be described as a JSON schema: {exc}",
                tool_name=tool_name,
                parameter=param.name,
            ) from exc

        info: dict[str, Any] = {"alias": param.name}

        if param.default is not inspect.Parameter.empty:
            info["default"] = param.default

        text = doc.param(param.name)

        if text and not _has_description(param.annotation):
            info["description"] = text

        internal = f"arg_{param.name}"
        mapping[param.name] = internal
        fields[internal] = (param.annotation, Field(**info) if param.default is not inspect.Parameter.empty else Field(..., **info))

    return _assemble(
        tool_name,
        description if description is not None else doc.description,
        fields,
        mapping,
        context_param,
        strict=strict,
        inline_refs=inline_refs,
        allow_extra=allow_extra,
    )


def build_tool_schema_from_model(
    model: type[BaseModel],
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
    inline_refs: bool = True,
) -> ToolSchema:
    """Build a ``ToolSchema`` from a Pydantic model whose fields are the tool's arguments.

    Handy for class-based tools and for reusing a model you already have. Validation
    uses your model as it is, so its validators and config apply.
    """
    tool_name = _check_name(name or model.__name__)
    raw = model.model_json_schema()

    if raw.get("type") != "object":
        raise ToolDefinitionError(f"Tool '{tool_name}': the model must describe a JSON object.", tool_name=tool_name)

    parameters = simplify_schema(raw, inline_refs=inline_refs)
    parameters.pop("description", None)
    text = description if description is not None else (inspect.getdoc(model) or "")

    if strict:
        parameters = to_strict_schema(parameters)

    return ToolSchema(
        name=tool_name,
        description=parse_docstring(text).description if description is None else text,
        parameters=parameters,
        args_model=model,
        strict=strict,
        fields={field: field for field in model.model_fields},
    )


def _assemble(
    tool_name: str,
    description: str,
    fields: dict[str, Any],
    mapping: dict[str, str],
    context_param: str | None,
    *,
    strict: bool,
    inline_refs: bool,
    allow_extra: bool,
) -> ToolSchema:
    config = ConfigDict(extra="ignore" if allow_extra else "forbid", populate_by_name=False)
    args_model = create_model(f"{tool_name}_arguments", __config__=config, **fields)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = args_model.model_json_schema(by_alias=True)

    parameters = simplify_schema(raw, inline_refs=inline_refs)
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})

    if strict:
        parameters = to_strict_schema(parameters)

    return ToolSchema(
        name=tool_name,
        description=description,
        parameters=parameters,
        args_model=args_model,
        context_param=context_param,
        strict=strict,
        fields=mapping,
    )
