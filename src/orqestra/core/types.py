"""Request, response and supporting types shared across the SDK.

``core.messages`` defines *what is said*; this module defines *how a model call is
asked for and answered*. These are the provider-neutral contracts every layer
speaks:

* the ``LLM`` client builds a ``ChatRequest`` and returns a ``ChatResponse``;
* every provider adapter translates ``ChatRequest`` to its wire format and
  builds a ``ChatResponse`` back;
* the router, retry logic and tracer record each try as an ``Attempt``;
* ``@oq.tool`` produces a ``ToolSpec`` that rides on the request.

Contents
--------
==========================  =====================================================
``ChatRequest``             Everything needed for one model call.
``ChatResponse``            What came back (alias ``LLMResponse``).
``Attempt``                 One try against one provider (primary, retry, fallback).
``FinishReason``            Normalised "why the model stopped" (+ a normaliser).
``ToolSpec``                A tool the model may call: name, description, JSON schema.
``ToolChoice``              ``auto`` / ``none`` / ``required`` / a specific tool.
``ResponseFormat``          Plain text, JSON mode, a JSON schema (structured output), or a regex.
``ReasoningConfig``         Thinking effort / budget, provider-neutral.
``EmbeddingRequest``        Input for an embeddings call.
``EmbeddingResponse``       Vectors back.
==========================  =====================================================

Design rules
------------
1. **Neutral, with an escape hatch.** Common knobs are typed fields.
   Anything provider-specific goes in ``provider_options["<provider>"]`` and is
   merged into that provider's request body only; other providers ignore it, so
   a request stays valid when the router falls back to a different provider.
2. **Lenient in, strict out.** ``ChatRequest(messages="hi")``, tools as decorated
   functions or OpenAI / Anthropic style dicts, ``response_format=MyModel`` and
   ``tool_choice="web_search"`` are all accepted and normalised. What is stored is
   always fully validated.
3. **Fail before the network.** A bad request raises ``InvalidRequestError``
   locally. ``ChatRequest.check()`` additionally validates the conversation
   structure (orphaned tool calls ...) and raises ``ConversationError``; the
   client calls it before every send.
4. **Immutable.** Use ``request.evolve(...)`` for variants (a fallback with
   another model, a streaming copy).

This module imports ``core.messages``, ``core.usage``, ``core.ids``,
``core.errors`` and ``core.models`` only.
"""

from __future__ import annotations

import builtins
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from .errors import (
    InvalidRequestError,
    UnsupportedFeatureError,
    UnsupportedParameterError,
)
from .ids import new_request_id
from .jsonschema import simplify_schema, to_strict_schema
from .messages import (
    AIMessage,
    Message,
    PromptInput,
    ToolCall,
    coerce_messages,
    validate_conversation,
)
from .models import OrqestraModel
from .typed_output import (
    SUPPORTED,
    describe_type,
    is_structured_type,
    structured_schema,
    to_jsonable,
)
from .usage import Usage

_MISSING: Any = ...
"""Default shown in the static ``__init__`` signatures below: "not given" (never evaluated at runtime)."""

__all__ = [
    "Attempt",
    "AttemptKind",
    "AttemptStatus",
    "ChatRequest",
    "ChatResponse",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "FinishReason",
    "LLMResponse",
    "Modality",
    "ModelCapabilities",
    "ReasoningConfig",
    "ReasoningLike",
    "ResponseFormat",
    "ResponseFormatLike",
    "RoutingCandidate",
    "RoutingDecision",
    "ToolChoice",
    "ToolChoiceLike",
    "ToolLike",
    "ToolSpec",
    "coerce_tool",
    "normalize_finish_reason",
]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class _RequestModel(OrqestraModel):
    """Base for models the caller builds: failures raise ``InvalidRequestError``."""

    validation_error_class = InvalidRequestError


# ============================================================================
# FINISH REASONS
# ============================================================================

FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "refusal", "pause", "error", "other"]
"""Why the model stopped, in one vocabulary for every provider.

=================  ==============================================================
``stop``           Finished naturally (or hit a stop sequence).
``length``         Hit the output token limit or the context window.
``tool_calls``     Stopped to call tools; run them and continue.
``content_filter`` Blocked by a safety / policy filter.
``refusal``        The model declined to answer.
``pause``          Server-side pause; send the conversation back to continue.
``error``          Generation failed (e.g. malformed function call).
``other``          Unknown or missing.
=================  ==============================================================
"""

_FINISH_MAP: dict[str, FinishReason] = {
    # natural stop
    "stop": "stop", "end_turn": "stop", "stop_sequence": "stop", "complete": "stop",
    "end": "stop", "eos": "stop", "done": "stop", "finished": "stop", "completed": "stop",
    # length / context
    "length": "length", "max_tokens": "length", "max_output_tokens": "length",
    "model_context_window_exceeded": "length", "context_length_exceeded": "length",
    # tool use
    "tool_calls": "tool_calls", "tool_use": "tool_calls", "function_call": "tool_calls",
    "tool_call": "tool_calls", "tool_calls_required": "tool_calls",
    # filtered
    "content_filter": "content_filter", "content_filtered": "content_filter", "safety": "content_filter",
    "recitation": "content_filter", "blocklist": "content_filter", "prohibited_content": "content_filter",
    "spii": "content_filter", "image_safety": "content_filter", "guardrail_intervened": "content_filter",
    "language": "content_filter",
    # refusal / pause
    "refusal": "refusal", "pause_turn": "pause",
    # failures
    "error": "error", "failed": "error", "malformed_function_call": "error",
    "unexpected_tool_call": "error", "too_many_tool_calls": "error", "error_toxic": "error",
}


def normalize_finish_reason(raw: str | None, *, has_tool_calls: bool = False) -> FinishReason:
    """Map any provider's finish reason to the neutral ``FinishReason``.

    ``has_tool_calls`` fixes a common inconsistency: Gemini (and some
    OpenAI-compatible servers such as Ollama) report plain ``STOP`` even when the
    model asked for tools. If the reply carries tool calls and the provider said
    "stop", the result is ``"tool_calls"``.
    """
    key = (raw or "").strip().lower().removeprefix("finish_reason_")
    reason = _FINISH_MAP.get(key, "other")

    if has_tool_calls and reason in {"stop", "other"}:
        return "tool_calls"

    return reason


# ============================================================================
# TOOLS
# ============================================================================

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ToolSpec(_RequestModel):
    """A tool the model may call: a name, a description and a JSON schema.

    This is the provider-neutral definition. ``@oq.tool`` builds one from a
    function's signature and docstring; MCP servers and integrations build them
    too. Adapters translate it: OpenAI ``{"type": "function", "function": ...}``,
    Anthropic ``{"name", "description", "input_schema"}``, Gemini function
    declarations.

    ``name`` is limited to ``[a-zA-Z0-9_-]`` and 64 characters, the common
    denominator of every provider. ``parameters`` must be a JSON-schema object.
    """

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    strict: bool | None = None
    type: Literal["function", "mcp", "custom", "builtin"] = "function"
    provider_data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        value = value.strip()

        if not _TOOL_NAME_RE.match(value):
            raise ValueError(
                f"Invalid tool name {value!r}: use 1-64 letters, digits, underscores or hyphens."
            )

        return value

    @field_validator("parameters", mode="before")
    @classmethod
    def _default_parameters(cls, value: Any) -> Any:
        return {"type": "object", "properties": {}} if value in (None, {}) else value

    @field_validator("parameters")
    @classmethod
    def _check_parameters(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "object":
            raise ValueError("Tool parameters must be a JSON schema of type 'object'.")

        return value

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Self:
        """Build from an OpenAI (Chat or Responses), Anthropic or Orqestra-style dict."""
        payload = dict(data)
        kind = payload.get("type")
        function = payload.get("function")

        if isinstance(function, Mapping):  # OpenAI Chat Completions
            payload = {**function, "type": "function"}
        elif kind not in (None, "function", "mcp", "custom", "builtin") and "name" not in payload:
            return cls(name=str(kind), type="builtin", provider_data={"raw": dict(data)})  # hosted tool

        if "input_schema" in payload and "parameters" not in payload:  # Anthropic
            payload["parameters"] = payload.pop("input_schema")

        allowed = {"name", "description", "parameters", "strict", "type", "provider_data"}
        extra = {k: v for k, v in payload.items() if k not in allowed}

        if extra:
            payload = {k: v for k, v in payload.items() if k in allowed}
            payload["provider_data"] = {**payload.get("provider_data", {}), "extra": extra}

        if "name" not in payload:
            raise ValueError("Tool definition is missing a 'name'.")

        return cls(**payload)


def coerce_tool(tool: Any) -> ToolSpec:
    """Normalise one tool-like value into a ``ToolSpec``.

    Accepts a ``ToolSpec``; any object with a ``spec`` attribute holding one (what
    ``@oq.tool`` returns); an object with a ``to_spec()`` method; or a dict in
    OpenAI, Anthropic or Orqestra format.

    Raises:
        TypeError: The value is none of these.
        ValueError: A dict is not a valid tool definition.
    """
    if isinstance(tool, ToolSpec):
        return tool

    spec = getattr(tool, "spec", None)

    if isinstance(spec, ToolSpec):
        return spec

    to_spec = getattr(tool, "to_spec", None)

    if callable(to_spec):
        result = to_spec()

        if isinstance(result, ToolSpec):
            return result

    if isinstance(tool, Mapping):
        return ToolSpec.from_mapping(tool)

    raise TypeError(
        f"Cannot use {type(tool).__name__} as a tool. Pass an @oq.tool function, a ToolSpec, or a tool dict."
    )


class ToolChoice(_RequestModel):
    """How the model may use the available tools.

    ================  ==========================================================
    ``auto``          The model decides (default).
    ``none``          The model must not call tools.
    ``required``      The model must call some tool (Anthropic ``any``).
    ``tool``          The model must call the tool named ``name``.
    ================  ==========================================================

    Build one from a plain value with ``ToolChoice.coerce``:
    ``"auto"``, ``"none"``, ``"required"``, ``"any"``, a tool name, or an OpenAI /
    Anthropic style dict.
    """

    mode: Literal["auto", "none", "required", "tool"] = "auto"
    name: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.mode == "tool" and not self.name:
            raise ValueError("tool_choice mode 'tool' needs a tool name.")

        if self.mode != "tool" and self.name is not None:
            raise ValueError(f"tool_choice mode '{self.mode}' does not take a tool name.")

        return self

    @classmethod
    def coerce(cls, value: Any) -> Self:
        if value is None:
            return cls()

        if isinstance(value, ToolChoice):
            return value  # type: ignore[return-value]

        if isinstance(value, ToolSpec):
            return cls(mode="tool", name=value.name)

        if isinstance(value, str):
            key = value.strip()
            lowered = key.lower()

            if lowered in {"auto", "none", "required"}:
                return cls(mode=lowered)  # type: ignore[arg-type]

            if lowered == "any":
                return cls(mode="required")

            return cls(mode="tool", name=key)

        if isinstance(value, Mapping):
            kind = value.get("type")
            function = value.get("function")

            if isinstance(function, Mapping) and function.get("name"):  # OpenAI
                return cls(mode="tool", name=function["name"])

            if kind in {"auto", "none"}:
                return cls(mode=kind)

            if kind in {"any", "required"}:
                return cls(mode="required")

            if kind in {"tool", "function"} and value.get("name"):  # Anthropic / Responses
                return cls(mode="tool", name=value["name"])

            if "mode" in value:
                return cls(**dict(value))

        raise ValueError(f"Cannot interpret tool_choice: {value!r}")


# ============================================================================
# STRUCTURED OUTPUT AND REASONING
# ============================================================================


class ResponseFormat(_RequestModel):
    """The shape of the model's answer.

    ``text`` (default), ``json_object`` (valid JSON, any shape) or ``json_schema``
    (valid JSON matching ``json_schema``: structured output). Build from a
    Pydantic class with ``ResponseFormat.from_model(MyModel)`` or just pass the
    class as ``response_format=`` and ``coerce`` does it.
    """

    type: Literal["text", "json_object", "json_schema", "regex"] = "text"
    name: str = "response"
    json_schema: dict[str, Any] | None = None
    pattern: str | None = None
    strict: bool = True
    description: str | None = None

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", value.strip())[:64]

        if not cleaned:
            raise ValueError("Response format name cannot be empty.")

        return cleaned

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.type == "json_schema" and not self.json_schema:
            raise ValueError("response_format 'json_schema' needs a json_schema.")

        if self.type != "json_schema" and self.json_schema is not None:
            raise ValueError(f"response_format '{self.type}' does not take a json_schema.")

        if self.type == "regex":
            if not self.pattern:
                raise ValueError("response_format 'regex' needs a pattern.")

            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise ValueError(f"response_format pattern is not a valid regular expression: {exc}") from exc
        elif self.pattern is not None:
            raise ValueError(f"response_format '{self.type}' does not take a pattern.")

        return self

    @classmethod
    def regex(cls, pattern: str | re.Pattern[str]) -> Self:
        """The whole answer must match ``pattern`` (a regular expression), for example ``"(positive|neutral|negative)"``.

        Providers that constrain decoding with a regex (Together) enforce it while generating; the client then checks the
        final text matches (``fullmatch``) and raises ``StructuredOutputError`` if not. Models that cannot constrain output
        with a regex are skipped when routing and refuse the request otherwise.
        """
        return cls(type="regex", pattern=pattern.pattern if isinstance(pattern, re.Pattern) else pattern)

    @classmethod
    def from_model(cls, model: builtins.type[BaseModel], *, name: str | None = None, strict: bool = True) -> Self:
        """Structured output from a Pydantic model class."""
        return cls(
            type="json_schema",
            name=name or model.__name__,
            json_schema=simplify_schema(model.model_json_schema()),
            strict=strict,
            description=(model.__doc__ or "").strip() or None,
        )

    @classmethod
    def from_type(cls, target: Any, *, name: str | None = None, strict: bool = True) -> Self:
        """Structured output from any supported Python type (dataclass, TypedDict, NamedTuple, Enum, ``list[Model]`` ...).

        A Pydantic class is the same as ``from_model``. Types that are not JSON objects are wrapped as
        ``{"result": ...}`` for the provider; parsing unwraps them.
        """
        if isinstance(target, type) and issubclass(target, BaseModel):
            return cls.from_model(target, name=name, strict=strict)

        return cls(
            type="json_schema",
            name=name or describe_type(target),
            json_schema=structured_schema(target),
            strict=strict,
            description=(getattr(target, "__doc__", None) or "").strip() or None if isinstance(target, type) else None,
        )

    def provider_schema(self) -> dict[str, Any] | None:
        """The schema to send to a provider: strict-mode form when ``strict`` is true, else as given.

        Strict form (OpenAI, Together ...): every object has ``additionalProperties: false`` and
        lists all properties as required; optional ones become nullable and defaults are dropped.
        A model may therefore answer ``null`` for a field that had a default, so parse with
        care (drop ``None`` for fields that were not required).
        """
        if self.json_schema is None:
            return None

        return to_strict_schema(self.json_schema) if self.strict else dict(self.json_schema)

    @classmethod
    def coerce(cls, value: Any) -> Self:
        if value is None:
            return cls()

        if isinstance(value, ResponseFormat):
            return value  # type: ignore[return-value]

        if isinstance(value, re.Pattern):
            return cls.regex(value)

        if is_structured_type(value):
            return cls.from_type(value)

        if isinstance(value, str):
            key = value.strip().lower()

            if key in {"json", "json_object"}:
                return cls(type="json_object")

            if key == "text":
                return cls(type="text")

            raise ValueError(f"Unknown response_format {value!r}: use 'text', 'json_object' or a schema.")

        if isinstance(value, Mapping):
            payload = dict(value)
            kind = payload.get("type")
            nested = payload.get("json_schema")

            if kind == "json_schema" and isinstance(nested, Mapping) and "schema" in nested:  # OpenAI
                return cls(
                    type="json_schema",
                    name=nested.get("name", "response"),
                    json_schema=dict(nested["schema"]),
                    strict=nested.get("strict", True),
                    description=nested.get("description"),
                )

            if kind in {"text", "json_object", "json_schema", "regex"}:
                return cls(**payload)

            if "properties" in payload or payload.get("type") == "object":  # a bare JSON schema
                return cls(type="json_schema", name=payload.get("title", "response"), json_schema=payload)

        raise ValueError(f"Cannot interpret response_format: {value!r}. Use 'json', a JSON schema dict, or {SUPPORTED}.")


class ReasoningConfig(_RequestModel):
    """How much a reasoning-capable model should think, provider-neutral.

    ``effort`` is a level (``"minimal"``, ``"low"``, ``"medium"``, ``"high"`` ...;
    providers keep adding levels, so any lowercase string is accepted and the
    adapter maps or rejects it). ``budget_tokens`` is an explicit thinking budget
    for providers that use one (Anthropic, Gemini). ``summary`` asks for a
    readable reasoning summary where supported. ``include_thoughts`` asks the
    provider to return thought content.

    Adapters use whichever fields their provider understands and ignore the rest.
    ``ReasoningConfig.coerce`` accepts ``"high"``, ``4096`` (a token budget), a
    dict, or a ``ReasoningConfig``.
    """

    effort: str | None = None
    budget_tokens: int | None = Field(default=None, ge=0)
    summary: Literal["auto", "concise", "detailed"] | None = None
    include_thoughts: bool | None = None

    @property
    def is_empty(self) -> bool:
        """True when nothing is set (the provider's default behaviour applies)."""
        return self.effort is None and self.budget_tokens is None and self.summary is None and self.include_thoughts is None

    @field_validator("effort")
    @classmethod
    def _lower(cls, value: str | None) -> str | None:
        return value.strip().lower() or None if value is not None else None

    def require_effort(self, accepted: Collection[str], *, provider: str = "", model: str = "") -> str | None:
        """Return ``effort`` after checking the provider accepts it; adapters call this, so all are equally strict.

        Nothing is mapped or rounded: asking for ``"max"`` where only low, medium and
        high exist silently gives a different thinking level than requested, which
        changes cost and answer quality. So an unknown level raises instead.

        Args:
            accepted: The levels this provider (or model) takes, lowercase.
            provider, model: For the error message.

        Returns:
            The effort level, or ``None`` when none was requested.

        Raises:
            UnsupportedParameterError: ``effort`` is not one of ``accepted``. The
                message lists what is accepted.
        """
        if self.effort is None or self.effort in accepted:
            return self.effort

        where = "/".join(part for part in (provider, model) if part) or "This model"
        options = ", ".join(accepted if isinstance(accepted, (list, tuple)) else sorted(accepted)) or "none"

        raise UnsupportedParameterError(
            f"{where} does not accept reasoning effort {self.effort!r}. Accepted levels: {options}.",
            parameter="reasoning.effort",
            provider=provider,
            model=model,
        )

    @classmethod
    def coerce(cls, value: Any) -> Self:
        if value is None:
            return cls()

        if isinstance(value, ReasoningConfig):
            return value  # type: ignore[return-value]

        if isinstance(value, bool):
            return cls(effort="medium") if value else cls(effort="none")

        if isinstance(value, int):
            return cls(budget_tokens=value)

        if isinstance(value, str):
            return cls(effort=value)

        if isinstance(value, Mapping):
            return cls(**dict(value))

        raise ValueError(f"Cannot interpret reasoning config: {value!r}")


# ============================================================================
# CHAT REQUEST
# ============================================================================

# ----------------------------------------------------------------------
# What callers may pass (the stored fields are always the strict types)
# ----------------------------------------------------------------------


class _HasSpec(Protocol):
    """Anything with a ``spec`` attribute holding a ``ToolSpec`` (what ``@oq.tool`` returns)."""

    @property
    def spec(self) -> ToolSpec: ...


class _HasToSpec(Protocol):
    """Anything with a ``to_spec()`` method returning a ``ToolSpec``."""

    def to_spec(self) -> ToolSpec: ...


ToolLike = ToolSpec | Mapping[str, Any] | _HasSpec | _HasToSpec
"""A tool as accepted by ``ChatRequest``: a ``ToolSpec``, an ``@oq.tool`` object, or an OpenAI / Anthropic style dict."""

ToolChoiceLike = ToolChoice | ToolSpec | str | Mapping[str, Any]
"""``"auto"``, ``"none"``, ``"required"``, ``"any"``, a tool name, a ``ToolSpec`` or a provider-style dict."""

ResponseFormatLike = ResponseFormat | builtins.type[BaseModel] | str | Mapping[str, Any] | re.Pattern[str]
"""A ``ResponseFormat``, a Pydantic class (structured output), ``"json"`` / ``"text"``, a dict, or a compiled regex."""

ReasoningLike = ReasoningConfig | str | int | bool | Mapping[str, Any]
"""A ``ReasoningConfig``, an effort level (``"high"``), a token budget (``4096``) or a dict."""



class ChatRequest(_RequestModel):
    """Everything needed for one model call, independent of provider.

    Only ``messages`` is required. ``model`` may be left ``None`` when a router or
    the client's default supplies it.

    Example:
        >>> req = ChatRequest(
        ...     model="openai:gpt-5",
        ...     messages=[system("Be brief."), user("Hi")],
        ...     temperature=0.2,
        ...     tools=[web_search],
        ...     response_format=Answer,          # a Pydantic class
        ...     provider_options={"anthropic": {"top_k": 40}},
        ... )

    Notes:
        * ``messages`` accepts anything ``coerce_messages`` does: a string, tuples,
          provider-style dicts, message objects.
        * ``stop`` accepts a string or a list.
        * Sampling parameters are range-checked locally. Parameters a provider
          does not support are the *adapter's* decision (drop, clamp or raise),
          because that depends on the model.
        * ``check()`` validates the conversation structure; the client calls it
          before sending.
    """

    messages: list[Message]
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, gt=0)
    stop: tuple[str, ...] = ()
    seed: int | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    tools: list[ToolSpec] = Field(default_factory=list)
    tool_choice: ToolChoice = Field(default_factory=ToolChoice)
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat = Field(default_factory=ResponseFormat)
    reasoning: ReasoningConfig = Field(default_factory=ReasoningConfig)
    stream: bool = False
    user: str | None = None
    timeout: float | None = Field(default=None, gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    provider_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    idempotency_key: str | None = None
    request_id: str = Field(default_factory=new_request_id)

    if TYPE_CHECKING:
        # Static signature: what callers may pass. At runtime pydantic builds the
        # real __init__ and the validators below normalise these inputs to the
        # strict field types above. (Kept in sync with the fields by a test.)
        def __init__(
            self,
            *,
            messages: PromptInput,
            model: str | None = _MISSING,
            temperature: float | None = _MISSING,
            top_p: float | None = _MISSING,
            top_k: int | None = _MISSING,
            max_tokens: int | None = _MISSING,
            stop: str | Sequence[str] | None = _MISSING,
            seed: int | None = _MISSING,
            presence_penalty: float | None = _MISSING,
            frequency_penalty: float | None = _MISSING,
            tools: ToolLike | Iterable[ToolLike] | None = _MISSING,
            tool_choice: ToolChoiceLike | None = _MISSING,
            parallel_tool_calls: bool | None = _MISSING,
            response_format: ResponseFormatLike | None = _MISSING,
            reasoning: ReasoningLike | None = _MISSING,
            stream: bool = _MISSING,
            user: str | None = _MISSING,
            timeout: float | None = _MISSING,
            metadata: dict[str, Any] = _MISSING,
            provider_options: dict[str, dict[str, Any]] = _MISSING,
            idempotency_key: str | None = _MISSING,
            request_id: str = _MISSING,
        ) -> None: ...

    # ----------------------------------------------------------- normalising
    @field_validator("messages", mode="before")
    @classmethod
    def _coerce_messages(cls, value: Any) -> Any:
        return coerce_messages(value)

    @field_validator("messages")
    @classmethod
    def _not_empty(cls, value: list[Message]) -> list[Message]:
        if not value:
            raise ValueError("A request needs at least one message.")

        return value

    @field_validator("stop", mode="before")
    @classmethod
    def _coerce_stop(cls, value: Any) -> Any:
        if value is None:
            return ()

        if isinstance(value, str):
            return (value,)

        return tuple(value)

    @field_validator("tools", mode="before")
    @classmethod
    def _coerce_tools(cls, value: Any) -> Any:
        if value is None:
            return []

        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            value = [value]

        try:
            return [coerce_tool(tool) for tool in value]
        except TypeError as exc:  # pydantic only wraps ValueError
            raise ValueError(str(exc)) from exc

    @field_validator("tool_choice", mode="before")
    @classmethod
    def _coerce_tool_choice(cls, value: Any) -> Any:
        return ToolChoice.coerce(value)

    @field_validator("response_format", mode="before")
    @classmethod
    def _coerce_response_format(cls, value: Any) -> Any:
        return ResponseFormat.coerce(value)

    @field_validator("reasoning", mode="before")
    @classmethod
    def _coerce_reasoning(cls, value: Any) -> Any:
        return ReasoningConfig.coerce(value)

    @model_validator(mode="after")
    def _check_tools(self) -> Self:
        names = [tool.name for tool in self.tools]
        duplicates = sorted({n for n in names if names.count(n) > 1})

        if duplicates:
            raise ValueError(f"Duplicate tool names: {duplicates}.")

        choice = self.tool_choice

        if choice.mode in {"required", "tool"} and not self.tools:
            raise ValueError(f"tool_choice '{choice.mode}' needs at least one tool.")

        if choice.mode == "tool" and choice.name not in names:
            raise ValueError(f"tool_choice names '{choice.name}', which is not in tools {names}.")

        return self

    # ----------------------------------------------------------- construction
    @classmethod
    def of(cls, prompt: PromptInput, **kwargs: Any) -> Self:
        """``ChatRequest.of("hello", model="openai:gpt-5")``."""
        return cls(messages=prompt, **kwargs)

    # ------------------------------------------------------------------ views
    @property
    def has_tools(self) -> bool:
        return bool(self.tools)

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self.tools]

    @property
    def wants_structured_output(self) -> bool:
        return self.response_format.type != "text"

    def options_for(self, provider: str) -> dict[str, Any]:
        """The ``provider_options`` meant for ``provider`` (empty if none)."""
        return dict(self.provider_options.get(provider, {}))

    # ---------------------------------------------------------- derived copies
    def append(self, *messages: PromptInput) -> Self:
        """Copy with more messages added at the end (e.g. tool results)."""
        extra: list[Message] = []

        for item in messages:
            extra.extend(coerce_messages(item))

        return self.evolve(messages=[*self.messages, *extra])

    def for_model(self, model: str | None) -> Self:
        """Copy targeting another model (what a fallback does)."""
        return self.evolve(model=model)

    def check(self, *, allow_pending_tool_calls: bool = False) -> Self:
        """Validate the conversation structure; return ``self`` for chaining.

        Raises:
            ConversationError: Orphaned tool results, unanswered tool calls,
                empty turns or mis-ordered results.
        """
        validate_conversation(self.messages, allow_pending_tool_calls=allow_pending_tool_calls)

        return self


# ============================================================================
# ATTEMPTS
# ============================================================================

AttemptKind = Literal["primary", "retry", "fallback"]
"""``primary``: first try on the first target. ``retry``: same target again.
``fallback``: a different target after the previous one gave up."""

AttemptStatus = Literal["success", "error"]


def _clip_message(text: str, limit: int = 500) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [+{len(text) - limit} chars]"


class RoutingCandidate(OrqestraModel):
    """One model the router considered for a request, and what it concluded.

    Attributes:
        id: The model id from the settings (what ``routing.prefer`` and ``fallback.order`` use).
        provider, model: Where it runs.
        role: ``primary`` (could be tried first) or ``fallback`` (only after a failure).
        estimated_cost_usd: Upper-bound cost before the call (no cache discount); ``None`` when unpriced.
        estimated_input_tokens, estimated_output_tokens: The numbers behind the estimate.
        output_assumed: The output size was assumed because nothing set a limit.
        position: Place in the order tried (1 = first); ``None`` when skipped.
        skipped: Why it will not be tried, or ``None``.
    """

    id: str
    provider: str | None = None
    model: str | None = None
    role: Literal["primary", "fallback"] = "primary"
    estimated_cost_usd: float | None = None
    estimated_input_tokens: int | None = None
    estimated_output_tokens: int | None = None
    output_assumed: bool = False
    position: int | None = None
    skipped: str | None = None


class RoutingDecision(OrqestraModel):
    """Which models a request may try, in what order, and why.

    Stored on ``ChatResponse.routing`` and sent as an ``LLMRouted`` event, so a trace can answer
    "why this model?" without guessing.

    Attributes:
        strategy: How the first model was chosen (``priority`` / ``cost`` / ``explicit``).
        fallback_order: How later models were ordered (``priority``, ``cost`` or ``explicit list``).
        max_cost_usd: The per-request cost cap in force, if any.
        chain: Model ids in the order they may be tried.
        chosen: The first model in ``chain``.
        reason: One sentence on why ``chosen`` came first.
        candidates: Every model considered, with its estimate and any reason it was skipped.
    """

    strategy: str
    fallback_order: str = "priority"
    max_cost_usd: float | None = None
    chain: list[str] = Field(default_factory=list)
    chosen: str | None = None
    reason: str = ""
    candidates: list[RoutingCandidate] = Field(default_factory=list)


class Attempt(OrqestraModel):
    """A record of one try against one provider.

    ``ChatResponse.attempts`` lists every try in order, so a single response
    shows exactly what happened: ``primary`` failed with a 429, one ``retry``
    failed with a timeout, a ``fallback`` to another provider succeeded. The
    tracer turns attempts into spans; the router uses them for health tracking.

    Build with ``Attempt.success(...)`` or ``Attempt.from_error(...)``.
    """

    number: int = Field(ge=1)
    kind: AttemptKind = "primary"
    provider: str
    model: str
    status: AttemptStatus
    started_at: datetime = Field(default_factory=_utcnow)
    duration_ms: float | None = Field(default=None, ge=0)
    backoff_ms: float | None = Field(default=None, ge=0)
    request_id: str | None = None
    error_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    status_code: int | None = None
    retryable: bool | None = None
    fallback_eligible: bool | None = None
    retry_after: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == "success"

    @classmethod
    def success(
        cls,
        *,
        number: int,
        provider: str,
        model: str,
        kind: AttemptKind = "primary",
        duration_ms: float | None = None,
        backoff_ms: float | None = None,
        request_id: str | None = None,
        started_at: datetime | None = None,
    ) -> Self:
        return cls(
            number=number,
            kind=kind,
            provider=provider,
            model=model,
            status="success",
            duration_ms=duration_ms,
            backoff_ms=backoff_ms,
            request_id=request_id,
            started_at=started_at or _utcnow(),
        )

    @classmethod
    def from_error(
        cls,
        error: BaseException,
        *,
        number: int,
        provider: str,
        model: str,
        kind: AttemptKind = "primary",
        duration_ms: float | None = None,
        backoff_ms: float | None = None,
        started_at: datetime | None = None,
    ) -> Self:
        """Record a failed try from any exception (Orqestra errors give full detail)."""
        status_code = getattr(error, "status_code", None)
        retry_after = getattr(error, "retry_after", None)

        return cls(
            number=number,
            kind=kind,
            provider=provider,
            model=model,
            status="error",
            duration_ms=duration_ms,
            backoff_ms=backoff_ms,
            request_id=getattr(error, "request_id", None),
            error_type=type(error).__name__,
            error_code=getattr(error, "code", None),
            error_message=_clip_message(str(error)),
            status_code=status_code if isinstance(status_code, int) else None,
            retryable=getattr(error, "retryable", None),
            fallback_eligible=getattr(error, "fallback_eligible", None),
            retry_after=float(retry_after) if isinstance(retry_after, (int, float)) else None,
            started_at=started_at or _utcnow(),
        )


# ============================================================================
# CHAT RESPONSE
# ============================================================================


class ChatResponse(OrqestraModel):
    """What a model call returns, the same for every provider. Alias: ``LLMResponse``.

    ``LLM.chat`` and ``LLM.achat`` return one, and so does ``stream.response`` once a stream is read. Besides
    the attributes below, the most-used values are properties: ``text`` (the reply), ``parsed`` (the typed
    object, with ``response_format``), ``tool_calls``, ``cost_usd``, ``reasoning`` and ``refusal``. For what
    happened on the way: ``served_by``, ``route``, ``route_reason``, ``retries``, ``fallback_used`` and
    ``is_truncated`` (the answer hit ``max_tokens``).

    Attributes:
        id: The provider's response id, when it gives one.
        request_id: The SDK's id for the request (matches ``ChatRequest.request_id``).
        provider_request_id: The provider's own request id (for support tickets).
        model, provider: What actually served the call. After a fallback these
            differ from what was requested.
        message: The assistant's reply, ready to append to the conversation.
        finish_reason: Why generation stopped (see ``FinishReason``).
        usage: Normalised token usage and cost.
        attempts: Every try that led to this response, in order.
        routing: Which models were considered and why this one came first (``None`` when none was chosen by routing).
        latency_ms: Total wall time including retries and fallbacks.
        parsed: The structured-output object when ``response_format`` was a
            Pydantic class and parsing succeeded.
        provider_data: Anything provider-specific worth keeping.
        created_at: When the response was received (UTC).

    Example:
        ```python
        import orqestra as oq

        llm = oq.LLM("openai:gpt-4o-mini")
        answer = llm.chat("In one sentence, what is an API?", max_tokens=60)

        print(answer.text)                             # the reply
        print(answer.provider, answer.model)           # who answered
        print(answer.usage.total_tokens, answer.cost_usd)
        print(answer.latency_ms, answer.is_truncated)  # how long it took; did it hit max_tokens?
        ```

        Continue the conversation with the reply:

        ```python
        history = [oq.user("Name a Nigerian dish.")]
        reply = llm.chat(history)
        history += [reply.as_message(), oq.user("How is it cooked?")]
        print(llm.chat(history).text)
        ```
    """

    id: str | None = None
    request_id: str = Field(default_factory=new_request_id)
    provider_request_id: str | None = None
    model: str
    provider: str
    message: AIMessage
    finish_reason: FinishReason = "stop"
    usage: Usage = Field(default_factory=Usage)
    attempts: list[Attempt] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0)
    created_at: datetime = Field(default_factory=_utcnow)
    routing: RoutingDecision | None = None
    parsed: Any = None
    provider_data: dict[str, Any] = Field(default_factory=dict)

    if TYPE_CHECKING:
        # Static signature (see ChatRequest): ``message`` may be a plain string and
        # ``usage`` a provider usage dict; both are normalised at runtime.
        def __init__(
            self,
            *,
            model: str,
            provider: str,
            message: AIMessage | str,
            id: str | None = _MISSING,
            request_id: str = _MISSING,
            provider_request_id: str | None = _MISSING,
            finish_reason: FinishReason = _MISSING,
            usage: Usage | Mapping[str, Any] | None = _MISSING,
            attempts: list[Attempt] = _MISSING,
            latency_ms: float | None = _MISSING,
            created_at: datetime = _MISSING,
            routing: RoutingDecision | None = _MISSING,
            parsed: Any = _MISSING,
            provider_data: dict[str, Any] = _MISSING,
        ) -> None: ...

    @field_validator("message", mode="before")
    @classmethod
    def _coerce_message(cls, value: Any) -> Any:
        if isinstance(value, str):
            return AIMessage(value)

        return value

    @field_validator("usage", mode="before")
    @classmethod
    def _coerce_usage(cls, value: Any) -> Any:
        return Usage.coerce(value)

    # ------------------------------------------------------------------ views
    @property
    def text(self) -> str:
        """The reply text."""
        return self.message.text

    def parsed_json(self) -> Any:
        """``parsed`` as plain JSON data (dicts, lists, strings, numbers ...), whatever type it is.

        Use it to return a structured answer from an API: a dataclass, Pydantic object or ``NamedTuple``
        becomes a dict, an Enum its value. ``None`` when the call asked for no structured output.
        """
        return None if self.parsed is None else to_jsonable(self.parsed)

    def parsed_json_text(self, *, indent: int | None = None) -> str:
        """The structured answer as a JSON string (``parsed_json()`` serialised; ``to_json`` is the whole response).

        Without a structured answer, the reply text is returned as a JSON string (quoted).
        """
        import json

        return json.dumps(self.parsed_json() if self.parsed is not None else self.text, indent=indent, ensure_ascii=False)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls

    @property
    def has_tool_calls(self) -> bool:
        return self.message.has_tool_calls

    @property
    def reasoning(self) -> str:
        return self.message.reasoning

    @property
    def refusal(self) -> str | None:
        return self.message.refusal.reason if self.message.refusal else None

    @property
    def cost_usd(self) -> float | None:
        return self.usage.cost_usd

    @property
    def served_by(self) -> str:
        """``"provider:model"`` that produced this response."""
        return f"{self.provider}:{self.model}"

    @property
    def route(self) -> list[str]:
        """Model ids routing allowed to be tried, in order (empty when no routing was recorded). Never ``None``, so no type-checker warning."""
        return list(self.routing.chain) if self.routing else []

    @property
    def route_reason(self) -> str:
        """Why the first model was chosen (empty when no routing was recorded). Never ``None``."""
        return self.routing.reason if self.routing else ""

    @property
    def is_truncated(self) -> bool:
        """True if generation stopped at the token limit."""
        return self.finish_reason == "length"

    @property
    def retries(self) -> int:
        return sum(1 for attempt in self.attempts if attempt.kind == "retry")

    @property
    def fallback_used(self) -> bool:
        return any(attempt.kind == "fallback" for attempt in self.attempts)

    @property
    def final_attempt(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    def as_message(self) -> AIMessage:
        """The assistant message with call details in ``metadata``.

        Metadata holds ``model``, ``provider``, ``request_id``, ``finish_reason``,
        ``usage`` and ``cost_usd``. It is never sent back to providers, so
        appending this message to a conversation is safe.
        """
        details: dict[str, Any] = {
            "model": self.model,
            "provider": self.provider,
            "request_id": self.provider_request_id or self.id or self.request_id,
            "finish_reason": self.finish_reason,
            "usage": _usage_summary(self.usage),
            "cost_usd": self.usage.cost_usd,
        }

        return self.message.evolve(metadata={**self.message.metadata, **details})


def _usage_summary(usage: Usage) -> dict[str, Any]:
    """Compact usage dict for message metadata (no raw provider payload)."""
    data = usage.to_dict(mode="json", exclude_defaults=True)
    data.pop("provider_data", None)
    data.pop("cost_usd", None)

    return data


LLMResponse = ChatResponse


# ============================================================================
# MODEL CAPABILITIES
# ============================================================================

Modality = Literal["text", "image", "audio", "video", "document"]
"""A kind of content a model can read or write."""

_MODALITY_BY_PART: dict[str, Modality] = {
    "image": "image",
    "audio": "audio",
    "video": "video",
    "document": "document",
}

_MODALITY_FEATURE: dict[Modality, str] = {
    "image": "vision",
    "audio": "audio_input",
    "video": "video_input",
    "document": "document_input",
}


class ModelCapabilities(_RequestModel):
    """What one model can do. Providers report it; the client checks it *before* the network.

    Without this, asking a text-only model to read an image, or a model without
    tool support to call a tool, fails with a provider-specific 400 *after* a
    round trip - and the router cannot tell that another model would have worked.
    ``check(request)`` raises ``UnsupportedFeatureError`` (a
    ``CapabilityMismatchError``, ``fallback_eligible``) so the router moves on.

    ``verified=False`` marks a model nobody has described (a custom vLLM
    deployment, a brand-new release): ``problems()`` then returns nothing and the
    provider decides. Refusing a request the model could have served is worse than
    letting the provider answer.

    Attributes:
        context_window: Maximum input + output tokens, if known.
        max_output_tokens: Maximum tokens the model may generate, if known.
        input_modalities: Content kinds the model can read (always includes text).
        output_modalities: Content kinds the model can produce.
        tools, parallel_tools: Function calling, and several calls in one turn.
        json_mode, structured_output: Valid-JSON mode, and JSON-schema output.
        regex_output: Can constrain the answer to a regular expression (``response_format`` of type ``regex``).
        reasoning: Exposes thinking controls.
        streaming: Supports streaming responses.
        temperature: Accepts sampling parameters (reasoning models often do not).
        system_messages: Accepts a system role (some reasoning models want ``developer``).
        prompt_caching: Supports prompt caching.
    """

    context_window: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    input_modalities: tuple[Modality, ...] = ("text",)
    output_modalities: tuple[Modality, ...] = ("text",)
    tools: bool = False
    parallel_tools: bool = False
    json_mode: bool = False
    structured_output: bool = False
    regex_output: bool = False
    reasoning: bool = False
    streaming: bool = True
    temperature: bool = True
    system_messages: bool = True
    prompt_caching: bool = False
    verified: bool = True

    @field_validator("input_modalities", "output_modalities")
    @classmethod
    def _with_text(cls, value: tuple[Modality, ...]) -> tuple[Modality, ...]:
        unique = tuple(dict.fromkeys(value))

        return unique if "text" in unique else ("text", *unique)

    @classmethod
    def unverified(cls) -> Self:
        """For a model nobody has described: nothing is ever rejected locally."""
        return cls(verified=False, tools=True, parallel_tools=True, json_mode=True, structured_output=True, regex_output=True)

    # ------------------------------------------------------------------ views
    @property
    def vision(self) -> bool:
        return "image" in self.input_modalities

    def accepts(self, modality: Modality) -> bool:
        """True if the model can read ``modality``."""
        return modality in self.input_modalities

    def supports(self, feature: str) -> bool:
        """True if ``feature`` is supported. Features: ``tools``, ``parallel_tools``,
        ``json_mode``, ``structured_output``, ``reasoning``, ``streaming``,
        ``temperature``, ``system_messages``, ``prompt_caching``, ``vision``,
        ``audio_input``, ``video_input``, ``document_input``.

        Raises:
            ValueError: Unknown feature name.
        """
        reverse: dict[str, Modality] = {name: modality for modality, name in _MODALITY_FEATURE.items()}

        if feature in reverse:
            return self.accepts(reverse[feature])

        if feature in {
            "tools", "parallel_tools", "json_mode", "structured_output", "regex_output",
            "reasoning", "streaming", "temperature", "system_messages", "prompt_caching",
        }:
            return bool(getattr(self, feature))

        raise ValueError(f"Unknown capability {feature!r}.")

    # ---------------------------------------------------------------- checks
    def problems(self, request: ChatRequest) -> list[str]:
        """Capabilities ``request`` needs that this model lacks (empty means fine).

        Each entry is a feature name usable with ``supports()``.
        """
        if not self.verified:
            return []

        missing: list[str] = []

        def need(feature: str, ok: bool) -> None:
            if not ok and feature not in missing:
                missing.append(feature)

        for message in request.messages:
            for part in message.parts:
                modality = _MODALITY_BY_PART.get(part.type)

                if modality is not None:
                    need(_MODALITY_FEATURE[modality], self.accepts(modality))

        need("tools", self.tools or not request.has_tools)
        need("parallel_tools", self.parallel_tools or request.parallel_tool_calls is not True or len(request.tools) < 2)
        need("json_mode", self.json_mode or self.structured_output or request.response_format.type != "json_object")
        need("structured_output", self.structured_output or request.response_format.type != "json_schema")
        need("regex_output", self.regex_output or request.response_format.type != "regex")
        need("streaming", self.streaming or not request.stream)

        if self.max_output_tokens is not None and request.max_tokens is not None and request.max_tokens > self.max_output_tokens:
            missing.append("max_output_tokens")

        return missing

    def check(self, request: ChatRequest, *, provider: str = "", model: str = "") -> None:
        """Raise ``UnsupportedFeatureError`` if the request needs something this model lacks."""
        missing = self.problems(request)

        if not missing:
            return

        where = "/".join(p for p in (provider, model) if p) or "This model"
        extra = f" (limit {self.max_output_tokens})" if "max_output_tokens" in missing else ""

        raise UnsupportedFeatureError(
            f"{where} cannot serve this request: it needs {', '.join(missing)}{extra}.",
            features=missing,
            provider=provider,
            model=model,
        )
"""Alias of ``ChatResponse``."""


# ============================================================================
# EMBEDDINGS
# ============================================================================


class EmbeddingRequest(_RequestModel):
    """Input for an embeddings call. ``input`` accepts one string or a list."""

    input: list[str]
    model: str | None = None
    dimensions: int | None = Field(default=None, gt=0)
    user: str | None = None
    timeout: float | None = Field(default=None, gt=0)
    provider_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    request_id: str = Field(default_factory=new_request_id)

    if TYPE_CHECKING:
        def __init__(
            self,
            *,
            input: str | Sequence[str],
            model: str | None = _MISSING,
            dimensions: int | None = _MISSING,
            user: str | None = _MISSING,
            timeout: float | None = _MISSING,
            provider_options: dict[str, dict[str, Any]] = _MISSING,
            request_id: str = _MISSING,
        ) -> None: ...

    @field_validator("input", mode="before")
    @classmethod
    def _listify(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [value]

        if isinstance(value, Sequence):
            return list(value)

        return value

    @field_validator("input")
    @classmethod
    def _check_input(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Embedding input cannot be empty.")

        if any(not item.strip() for item in value):
            raise ValueError("Embedding input cannot contain empty strings.")

        return value


class EmbeddingResponse(OrqestraModel):
    """Vectors returned by an embeddings call, one per input, in input order."""

    embeddings: list[list[float]]
    model: str
    provider: str
    usage: Usage = Field(default_factory=Usage)
    request_id: str = Field(default_factory=new_request_id)
    provider_request_id: str | None = None
    latency_ms: float | None = Field(default=None, ge=0)

    if TYPE_CHECKING:
        def __init__(
            self,
            *,
            embeddings: list[list[float]],
            model: str,
            provider: str,
            usage: Usage | Mapping[str, Any] | None = _MISSING,
            request_id: str = _MISSING,
            provider_request_id: str | None = _MISSING,
            latency_ms: float | None = _MISSING,
        ) -> None: ...

    @field_validator("usage", mode="before")
    @classmethod
    def _coerce_usage(cls, value: Any) -> Any:
        return Usage.coerce(value)

    @model_validator(mode="after")
    def _same_length(self) -> Self:
        if len({len(vector) for vector in self.embeddings}) > 1:
            raise ValueError("All embedding vectors must have the same length.")

        return self

    @property
    def dimensions(self) -> int:
        """Length of each vector (0 when there are none)."""
        return len(self.embeddings[0]) if self.embeddings else 0

    def __len__(self) -> int:
        return len(self.embeddings)
