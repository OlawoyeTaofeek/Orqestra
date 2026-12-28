# pyright: reportIncompatibleVariableOverride=false
# Subclasses narrow a field to a Literal (``role``, ``source_type``) so pydantic can
# discriminate the union. That is intentional and safe (the fields are frozen);
# pyright flags it only because it treats every attribute as mutable.
"""Provider-neutral messages for the Orqestra SDK.

This module defines the conversation layer: the five message classes, the
helpers that build them, the coercion that accepts every shape people actually
have, and the validation that catches malformed conversations before a network
request is made. Content blocks (text, images, reasoning, tool calls ...) live
in ``orqestra.core.blocks`` and are re-exported here for convenience.

Provider adapters translate these models to and from the native wire format of
OpenAI (Chat Completions and Responses), Anthropic, Gemini, Bedrock, Cohere,
Mistral, Ollama, vLLM and any OpenAI-compatible gateway.

Architecture::

    User input ──► coerce_messages() ──► validate_conversation()
                                              │
                          ┌───────────────────┴──────────────────┐
                          ▼                                      ▼
                  Message (typed, frozen)                 Provider adapter
                    ├── blocks: text / image / audio /     ├── OpenAI / Azure
                    │   video / document / reasoning /     ├── Anthropic
                    │   provider                           ├── Gemini
                    └── tool calls / tool results          └── Bedrock, Ollama ...

Messages and their names
------------------------
=====================  ============  ======================================  ========================
Message                ``role``      May contain                              Also known as
=====================  ============  ======================================  ========================
``SystemMessage``      system        text                                     ``system(...)``
``DeveloperMessage``   developer     text                                     ``developer(...)``
``HumanMessage``       user          text, image, audio, video, document,     ``UserMessage``,
                                     provider                                 ``user(...)``, ``human(...)``
``AIMessage``          assistant     text, reasoning, image, audio,           ``AssistantMessage``,
                                     provider + tool calls                    ``assistant(...)``, ``ai(...)``
``ToolMessage``        tool          text, image, document, provider          ``tool_result(...)``
=====================  ============  ======================================  ========================

``UserMessage`` *is* ``HumanMessage`` and ``AssistantMessage`` *is*
``AIMessage``: the same classes under two names, so ``isinstance`` and
``match`` work with either. The lowercase functions are the short way to build
them::

    chat = [
        system("You are a helpful assistant."),
        user("What is in this picture?", ImagePart.from_url("https://example.com/cat.png")),
    ]

``Message`` is the *union* of the five classes (discriminated on ``role``): use
it in type hints and for (de)serialising. Use ``BaseMessage`` with
``isinstance`` to test "is this any message".

Design rules
------------
1. **Neutral first, lossless always.** Provider-specific material that must
   survive a round trip lives in ``provider_data`` (keyed by provider name) or
   in a ``ProviderPart``, never in the neutral fields.
2. **Immutable values.** Every model is frozen. Derive a changed copy with
   ``message.evolve(...)`` (or ``model_copy(update=...)``: both are validated
   here). Treat nested lists and dicts as read-only.
3. **Lenient in, strict out.** ``coerce_message`` accepts strings, tuples and
   OpenAI / Anthropic / Gemini style dicts; everything it returns is fully
   validated. Bad input raises ``InvalidMessageError``, never a bare
   ``ValueError`` and never pydantic's ``ValidationError``.
4. **Fail early.** ``validate_conversation`` rejects orphaned tool calls,
   missing tool results, empty turns and mis-ordered results before a request
   is sent. Messages also reject parts they can never legally hold (an image in
   a system message, reasoning in a user message).

Reasoning: two places, one rule
-------------------------------
* ``ReasoningPart`` (inside ``content``) is the **authoritative record**.
  Adapters write it from provider responses and read it back when the
  conversation continues. It carries the signatures / encrypted data providers
  require.
* ``AIMessage.reasoning_summary`` is **display only**. Adapters never send it
  back to a provider.
* To show reasoning in a UI use ``AIMessage.display_reasoning``.

Out of scope here (see ``orqestra.core.types`` and ``orqestra.core.usage``):
responses, finish reasons, token usage and streaming events.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, ClassVar, Literal, Self, TypeVar, cast

from pydantic import (
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from .blocks import (
    TOOL_RESULT_PARTS,
    AudioBlock,
    AudioPart,
    Block,
    CacheControl,
    Citation,
    ContentInput,
    ContentItem,
    ContentPart,
    DocumentBlock,
    DocumentPart,
    ImageBlock,
    ImagePart,
    MessageContent,
    ProviderBlock,
    ProviderPart,
    ReasoningPart,
    Refusal,
    TextBlock,
    TextPart,
    ThinkingBlock,
    ToolCall,
    ToolCallBlock,
    ToolResult,
    ToolResultBlock,
    VideoBlock,
    VideoPart,
    _PartBase,
    normalise_content,
    parse_data_url,
    parse_tool_arguments,
    to_json_text,
)
from .errors import ConversationError, InvalidMessageError
from .models import OrqestraModel

__all__ = [
    # messages
    "AIMessage",
    "AssistantMessage",
    "BaseMessage",
    "DeveloperMessage",
    "HumanMessage",
    "Message",
    "SystemMessage",
    "ToolMessage",
    "UserMessage",
    # roles
    "ROLES",
    "Role",
    # inputs
    "MessageInput",
    "PromptInput",
    # builders
    "ai",
    "assistant",
    "developer",
    "human",
    "system",
    "tool_result",
    "user",
    # coercion / validation / serialisation
    "coerce_message",
    "coerce_messages",
    "format_messages",
    "message_to_dict",
    "messages_from_dicts",
    "messages_to_dicts",
    "split_system_messages",
    "validate_conversation",
    # re-exported from blocks
    "AudioBlock",
    "AudioPart",
    "Block",
    "CacheControl",
    "Citation",
    "ContentInput",
    "ContentPart",
    "DocumentBlock",
    "DocumentPart",
    "ImageBlock",
    "ImagePart",
    "MessageContent",
    "ProviderBlock",
    "ProviderPart",
    "ReasoningPart",
    "Refusal",
    "TextBlock",
    "TextPart",
    "ThinkingBlock",
    "ToolCall",
    "ToolCallBlock",
    "ToolResult",
    "ToolResultBlock",
    "VideoBlock",
    "VideoPart",
    "parse_data_url",
    "parse_tool_arguments",
    "to_json_text",
]

_T = TypeVar("_T")

Role = Literal["system", "developer", "user", "assistant", "tool"]
"""The five canonical message roles."""

ROLES: frozenset[str] = frozenset({"system", "developer", "user", "assistant", "tool"})

# ============================================================================
# MESSAGES
# ============================================================================


def _clip(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text

    return text[:max_chars] + f"... [+{len(text) - max_chars} chars]"


class BaseMessage(OrqestraModel):
    """Canonical base class for all Orqestra conversation messages.

    Messages are immutable. Content may be passed as the first positional
    argument, as ``content=``, or built with ``of``::

        HumanMessage("hi")
        HumanMessage(["describe this", ImagePart.from_url(url)])
        HumanMessage.of("describe this", ImagePart.from_url(url), name="amaka")

    Validation failures raise ``InvalidMessageError``.

    Attributes:
        role: Fixed per subclass; the discriminator used when loading from JSON.
        id: Optional identifier (assigned by your storage / memory layer).
        content: A string, or a list of content parts.
        name: Optional participant name (useful in multi-user chats).
        metadata: Free-form JSON-serialisable extras (UI flags, source ids).
            Never sent to providers.
        provider_data: Opaque per-provider round-trip material, keyed by
            provider name.
    """

    validation_error_class = InvalidMessageError

    role: str
    id: str | None = None
    content: MessageContent = ""
    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    provider_data: dict[str, Any] = Field(default_factory=dict)

    #: Human-readable label used by ``pretty()``.
    label: ClassVar[str] = "Message"
    #: The content parts this message type may legally hold.
    allowed_parts: ClassVar[tuple[type, ...]] = (TextPart,)

    def __init__(self, content: ContentInput = "", **data: Any) -> None:
        data["content"] = content
        super().__init__(**data)

    @field_validator("content", mode="before")
    @classmethod
    def _normalise(cls, value: Any) -> Any:
        return normalise_content(value)

    @model_validator(mode="after")
    def _check_parts(self) -> Self:
        for part in self.parts:
            if not isinstance(part, self.allowed_parts):
                raise ValueError(f"{type(self).__name__} cannot contain '{part.type}' content.")

        return self

    @classmethod
    def of(cls, *parts: ContentInput, **kwargs: Any) -> Self:
        """Build a message from one or more parts or lists of parts.

        ``HumanMessage.of("Describe", ImagePart.from_url(u))``
        """
        return cls(_join_inputs(parts), **kwargs)

    # ------------------------------------------------------------------ views
    @property
    def parts(self) -> list[ContentPart]:
        """Content as a list of parts (empty text gives an empty list)."""
        if isinstance(self.content, str):
            return [TextPart(text=self.content)] if self.content else []

        return list(self.content)

    @property
    def text(self) -> str:
        """All text parts joined. Images, reasoning and other parts are skipped."""
        if isinstance(self.content, str):
            return self.content

        return "".join(part.text for part in self.content if isinstance(part, TextPart))

    @property
    def has_media(self) -> bool:
        """True if the message carries any image, audio, video or document."""
        return any(isinstance(p, (ImagePart, AudioPart, VideoPart, DocumentPart)) for p in self.parts)

    @property
    def is_empty(self) -> bool:
        """True if the message carries nothing a provider could use."""
        return not self.parts

    @property
    def text_parts(self) -> list[TextPart]:
        """The text blocks, typed: ``message.text_parts[0].text`` is safe for a type checker."""
        return self.parts_of_type(TextPart)

    @property
    def reasoning_parts(self) -> list[ReasoningPart]:
        """The reasoning blocks, typed."""
        return self.parts_of_type(ReasoningPart)

    @property
    def images(self) -> list[ImagePart]:
        """The image blocks, typed."""
        return self.parts_of_type(ImagePart)

    def parts_of_type(self, kind: type[_T]) -> list[_T]:
        """Return the content parts that are instances of ``kind``."""
        return [part for part in self.parts if isinstance(part, kind)]

    def __str__(self) -> str:
        return self.text

    # ---------------------------------------------------------------- display
    def _header(self) -> str:
        return self.label + (f" ({self.name})" if self.name else "")

    def _extra_lines(self) -> list[str]:
        return []

    def pretty(self, *, max_chars: int | None = 500) -> str:
        """Human-readable rendering for terminals, notebooks and UIs.

        Media appear as one-line placeholders (never raw base64); long text is
        clipped to ``max_chars`` (``None`` disables clipping).
        """
        lines = [f"{self._header()}: {_clip(self.text, max_chars)}"]
        lines += [f"  [{d}]" for p in self.parts if (d := p.describe())]
        lines += self._extra_lines()

        return "\n".join(lines)


class SystemMessage(BaseMessage):
    """System-level instructions. Text only.

    Build one with ``SystemMessage("...")`` or ``system("...")``.
    """

    role: Literal["system"] = "system"
    label: ClassVar[str] = "System"

    def __init__(self, content: ContentInput = "", **data: Any) -> None:
        super().__init__(content, **data)


class DeveloperMessage(BaseMessage):
    """Developer-level instructions. Text only.

    Kept separate from system messages because some providers distinguish
    developer instructions from system instructions (OpenAI reasoning models).
    Adapters for providers without the distinction treat it as a system message.
    """

    role: Literal["developer"] = "developer"
    label: ClassVar[str] = "Developer"

    def __init__(self, content: ContentInput = "", **data: Any) -> None:
        super().__init__(content, **data)


class HumanMessage(BaseMessage):
    """Input from a person or an external system.

    May carry text, images, audio, video and documents. Also available as
    ``UserMessage``; build one with ``HumanMessage("...")`` or ``user("...")``.
    """

    role: Literal["user"] = "user"
    label: ClassVar[str] = "Human"
    allowed_parts: ClassVar[tuple[type, ...]] = (
        TextPart,
        ImagePart,
        AudioPart,
        VideoPart,
        DocumentPart,
        ProviderPart,
    )

    def __init__(self, content: ContentInput = "", **data: Any) -> None:
        super().__init__(content, **data)


class AIMessage(BaseMessage):
    """A model-generated turn. Also available as ``AssistantMessage``.

    Build one with ``AIMessage("...")`` or ``assistant("...")``, or from a model
    response with ``ChatResponse.as_message()``.

    Tool calls are kept separate from normal content. Reasoning follows one
    rule: ``ReasoningPart`` blocks in ``content`` (ahead of the text, the order
    providers require) are the authoritative record and are what adapters send
    back; ``reasoning_summary`` is a provider-exposed summary for **display
    only** and is never sent back. Use ``display_reasoning`` to show reasoning
    in a UI. ``refusal`` marks a model that declined.

    When created from a response, ``metadata`` holds ``model``, ``provider``,
    ``request_id``, ``finish_reason``, ``usage`` and ``cost_usd``.
    """

    role: Literal["assistant"] = "assistant"
    label: ClassVar[str] = "AI"
    allowed_parts: ClassVar[tuple[type, ...]] = (TextPart, ReasoningPart, ImagePart, AudioPart, ProviderPart)
    content: list[ContentPart] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    reasoning_summary: str | None = None
    refusal: Refusal | None = None

    def __init__(self, content: ContentInput = "", **data: Any) -> None:
        super().__init__(content, **data)

    @field_validator("content", mode="before")
    @classmethod
    def _normalise(cls, value: Any) -> Any:
        """An assistant message always holds a list of blocks (a string becomes one text block)."""
        content = normalise_content(value)

        if isinstance(content, str):
            return [TextPart(text=content)] if content else []

        return content

    @field_validator("tool_calls", mode="before")
    @classmethod
    def _coerce_calls(cls, value: Any) -> Any:
        if value is None:
            return []

        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            try:
                return _coerce_tool_calls(value)
            except TypeError as exc:  # pydantic only wraps ValueError
                raise ValueError(str(exc)) from exc

        return value

    @field_validator("refusal", mode="before")
    @classmethod
    def _coerce_refusal(cls, value: Any) -> Any:
        if isinstance(value, str):
            return Refusal(reason=value)

        return value

    @model_validator(mode="after")
    def _unique_tool_call_ids(self) -> Self:
        ids = [call.id for call in self.tool_calls]

        if len(ids) != len(set(ids)):
            raise ValueError("Tool call ids within a message must be unique.")

        return self

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def is_empty(self) -> bool:
        return not (self.parts or self.tool_calls or self.refusal)

    @property
    def reasoning(self) -> str:
        """Visible text of all reasoning blocks, joined (empty if none)."""
        return "".join(part.text or "" for part in self.parts if isinstance(part, ReasoningPart))

    @property
    def display_reasoning(self) -> str:
        """Reasoning text for a UI: the provider's summary if present, else the reasoning blocks."""
        return self.reasoning_summary or self.reasoning

    def _extra_lines(self) -> list[str]:
        lines = [f"  [reasoning summary: {_clip(self.reasoning_summary, 200)}]"] if self.reasoning_summary else []
        lines += [
            f"  -> {c.name}({', '.join(f'{k}={v!r}' for k, v in c.arguments.items())}) [{c.id}]"
            for c in self.tool_calls
        ]

        if self.refusal:
            lines.append(f"  [refusal: {self.refusal.reason}]")

        return lines


class ToolMessage(BaseMessage):
    """Result of executing a previously emitted tool call.

    Set ``is_error=True`` when the tool failed so the model knows the content is
    an error report (``ToolError.to_dict()`` makes a good payload). Build one
    with ``tool_result(call_id, value)`` or ``ToolCall.respond(value)``.
    """

    role: Literal["tool"] = "tool"
    label: ClassVar[str] = "Tool"
    allowed_parts: ClassVar[tuple[type, ...]] = TOOL_RESULT_PARTS
    tool_call_id: str
    is_error: bool = False

    def __init__(self, content: ContentInput = "", **data: Any) -> None:
        super().__init__(content, **data)

    @field_validator("tool_call_id")
    @classmethod
    def _validate_tool_call_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("tool_call_id cannot be empty.")

        return value

    def _header(self) -> str:
        return f"Tool[{self.tool_call_id}]" + (" ERROR" if self.is_error else "")


UserMessage = HumanMessage
"""Alias of ``HumanMessage`` (role ``user``): the same class."""

AssistantMessage = AIMessage
"""Alias of ``AIMessage`` (role ``assistant``): the same class."""

Message = Annotated[
    SystemMessage | DeveloperMessage | HumanMessage | AIMessage | ToolMessage,
    Field(discriminator="role"),
]
"""Union of the concrete messages, for annotations and (de)serialisation.
Use ``BaseMessage`` with ``isinstance``."""

_MESSAGE_ADAPTER: TypeAdapter[Any] = TypeAdapter(Message)

# ============================================================================
# BUILDERS
# ============================================================================


def _join_inputs(items: Sequence[ContentInput | None]) -> ContentInput:
    """Combine positional content arguments into one content value.

    ``("hi",)`` -> ``"hi"``; ``("look", image)`` -> ``["look", image]``; lists
    and tuples are spliced in, so ``user("a", [img1, img2])`` works. ``None``
    arguments are skipped and no arguments at all give ``""``.
    """
    flat: list[ContentItem] = []

    for item in items:
        if item is None:
            continue

        if isinstance(item, (str, _PartBase, Mapping)):
            flat.append(item)
        else:
            flat.extend(item)

    if not flat:
        return ""

    if len(flat) == 1:
        return flat[0]

    return flat


def user(*content: ContentInput, name: str | None = None, **kwargs: Any) -> HumanMessage:
    """Build a message from the user (the person talking to the model).

    Args:
        *content: Text and parts, in order: strings, ``ImagePart``, ``AudioPart``, ``DocumentPart``...
        name: An optional name for the speaker, for providers that use one.
        **kwargs: Other ``HumanMessage`` fields.

    Returns:
        A ``HumanMessage``.

    Example:
        ```python
        import orqestra as oq

        question = oq.user("What is the total on this receipt?", oq.ImagePart.from_url("https://example.com/receipt.jpg"))
        answer = oq.LLM("openai:gpt-4o-mini").chat([question])
        ```
    """
    return HumanMessage(_join_inputs(content), name=name, **kwargs)


def assistant(*content: ContentInput, name: str | None = None, **kwargs: Any) -> AIMessage:
    """Build a message from the model, for a conversation you write or replay.

    Use it to give the model an earlier answer, or an example of the answer you want (few-shot prompting).
    ``ChatResponse.as_message()`` gives the same kind of message for a real reply.

    Args:
        *content: The reply's text and parts.
        name: An optional name for the speaker.
        **kwargs: Other ``AIMessage`` fields, such as ``tool_calls=[ToolCall(name="lookup", arguments={...})]``
            for a turn in which the model called tools.

    Returns:
        An ``AIMessage``.

    Example:
        ```python
        import orqestra as oq

        answer = oq.LLM("openai:gpt-4o-mini").chat([
            oq.system("You are a shop assistant in Lagos. Answer in one sentence."),
            oq.user("Do you sell rice?"),
            oq.assistant("Yes, we sell 50 kg bags of rice."),
            oq.user("How much is one bag?"),
        ])
        ```
    """
    return AIMessage(_join_inputs(content), name=name, **kwargs)


def system(*content: ContentInput, name: str | None = None, **kwargs: Any) -> SystemMessage:
    """Build a system message: the instructions the model follows for the whole conversation.

    Put it first. ``chat(..., system="...")`` is a shortcut that adds one for a single call.

    Args:
        *content: The instructions.
        name: An optional name.
        **kwargs: Other ``SystemMessage`` fields.

    Returns:
        A ``SystemMessage``.

    Example:
        ```python
        import orqestra as oq

        messages = [oq.system("You answer in Hausa, in one sentence."), oq.user("What is the capital of Nigeria?")]
        print(oq.LLM("openai:gpt-4o-mini").chat(messages).text)
        ```
    """
    return SystemMessage(_join_inputs(content), name=name, **kwargs)


def developer(*content: ContentInput, name: str | None = None, **kwargs: Any) -> DeveloperMessage:
    """Build a developer message: ``developer("Answer in JSON.")``."""
    return DeveloperMessage(_join_inputs(content), name=name, **kwargs)


def tool_result(
    tool_call_id: str,
    value: Any,
    *,
    name: str | None = None,
    is_error: bool = False,
    max_chars: int | None = None,
    **kwargs: Any,
) -> ToolMessage:
    """Build the tool message that answers a tool call.

    ``value`` may be any Python value; it is JSON-encoded safely (see
    ``ToolResult.from_value``). Prefer ``ToolCall.respond(value)`` when you hold
    the call, since it fills in the tool name too.
    """
    return ToolResult.from_value(
        tool_call_id, value, is_error=is_error, max_chars=max_chars, **kwargs
    ).to_message(name=name)


human = user
"""Alias of ``user``."""

ai = assistant
"""Alias of ``assistant``."""

# ============================================================================
# MESSAGE COERCION
# ============================================================================

MessageInput = str | BaseMessage | ToolResult | Mapping[str, Any] | tuple[str, Any]
"""One message-like value."""

PromptInput = MessageInput | Sequence[MessageInput]
"""Anything accepted where a prompt is expected: one message-like value or a sequence of them."""

_ROLE_ALIASES = {
    "sys": "system",
    "human": "user",
    "ai": "assistant",
    "bot": "assistant",
    "model": "assistant",  # Gemini
    "function": "tool",  # legacy OpenAI
}

_TOOL_TYPE_ALIASES = {
    "tool_use": "function",  # Anthropic
    "tool_call": "function",
    "function_call": "function",  # OpenAI Responses
}


def _normalize_role(role: str) -> str:
    normalized = role.strip().lower()

    return _ROLE_ALIASES.get(normalized, normalized)


def _first_present(sources: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> Any:
    for source in sources:
        for key in keys:
            if source.get(key) is not None:
                return source[key]

    return None


def _coerce_tool_calls(tool_calls: Sequence[Mapping[str, Any] | ToolCall]) -> list[ToolCall]:
    """Convert provider-style or Orqestra-style tool calls into ``ToolCall``.

    Handles OpenAI (``{"function": {"name", "arguments"}}``), Anthropic
    (``{"name", "input"}``) and Orqestra's own flat format, so the output of
    ``message_to_dict`` round-trips losslessly. Invalid argument JSON is
    recorded in ``parse_error`` rather than raised.
    """
    result: list[ToolCall] = []

    for call in tool_calls:
        if isinstance(call, ToolCall):
            result.append(call)
            continue

        if not isinstance(call, Mapping):
            raise TypeError(f"Unsupported tool call type: {type(call).__name__}")

        function = call.get("function")
        function = function if isinstance(function, Mapping) else {}
        name = function.get("name") or call.get("name")

        if not name:
            raise ValueError("Tool call is missing a function name.")

        kind = call.get("type", "function")
        kind = _TOOL_TYPE_ALIASES.get(kind, kind)
        built = ToolCall.from_arguments(
            name,
            _first_present((function, call), ("arguments", "input", "args")),
            id=call.get("id"),
            type=kind,
            metadata=call.get("metadata") or {},
            provider_data=call.get("provider_data") or {},
        )

        if call.get("parse_error") or call.get("raw_arguments"):
            built = built.evolve(
                parse_error=call.get("parse_error") or built.parse_error,
                raw_arguments=call.get("raw_arguments") or built.raw_arguments,
            )

        result.append(built)

    return result


def _coerce_message(item: MessageInput) -> BaseMessage:
    if isinstance(item, BaseMessage):
        return item

    if isinstance(item, ToolResult):
        return item.to_message()

    if isinstance(item, str):
        return HumanMessage(item)

    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError("Message tuples must contain exactly (role, content).")

        role, content = item

        if not isinstance(role, str):
            raise ValueError(
                "A message tuple must start with a role string, e.g. ('user', 'hi'). "
                "To pass several messages, use a list."
            )

        return _coerce_message({"role": role, "content": content})

    if isinstance(item, Mapping):
        payload = dict(item)

        if "role" not in payload:
            raise ValueError("Message dict is missing 'role'. Add one of: system, developer, user, assistant, tool.")

        role = _normalize_role(str(payload.pop("role")))

        if role not in ROLES:
            raise ValueError(f"Unsupported message role: '{role}'.")

        if "parts" in payload and "content" not in payload:
            payload["content"] = payload.pop("parts")

        payload["role"] = role

        return _MESSAGE_ADAPTER.validate_python(payload)  # type: ignore[no-any-return]

    raise TypeError(f"Unsupported message type: {type(item).__name__}")


def _invalid(exc: ValidationError) -> InvalidMessageError:
    first = exc.errors()[0]
    where = ".".join(str(part) for part in first["loc"])

    return InvalidMessageError(f"Invalid message: {first['msg']} (at '{where}').")


def coerce_message(item: MessageInput) -> Message:
    """Convert a supported input representation into an Orqestra message.

    Supported inputs::

        "hello"                                                    # HumanMessage
        ("user", "hello")                                          # always (role, content)
        HumanMessage("hello")
        {"role": "user", "content": "hello"}                       # 'role' is required in dicts
        {"role": "model", "parts": [{"text": "hello"}]}            # Gemini
        {"role": "assistant", "tool_calls": [{"function": ...}]}   # OpenAI
        ToolResult(tool_call_id="call_1", content="42")

    Role aliases: ``human``, ``ai``, ``bot``, ``model``, ``function``, ``sys``.

    Raises:
        InvalidMessageError: For anything that cannot be interpreted. The
            message names the offending field.
    """
    try:
        return _coerce_message(item)  # type: ignore[return-value]
    except InvalidMessageError:
        raise
    except ValidationError as exc:
        raise _invalid(exc) from exc
    except (ValueError, TypeError) as exc:
        raise InvalidMessageError(f"Invalid message: {exc}") from exc


def coerce_messages(messages: PromptInput) -> list[Message]:
    """Normalise one or many message inputs.

    A ``(role, content)`` tuple is a single message; use a list for several. A
    tuple whose first item is not a string (a tuple *of* messages) is treated
    as a sequence.
    """
    if isinstance(messages, tuple):
        if messages and not isinstance(messages[0], str):
            return [coerce_message(message) for message in cast("Sequence[MessageInput]", messages)]

        return [coerce_message(cast("tuple[str, Any]", messages))]

    if isinstance(messages, (str, BaseMessage, ToolResult, Mapping)):
        return [coerce_message(messages)]

    if isinstance(messages, Sequence):
        return [coerce_message(message) for message in messages]

    raise InvalidMessageError(f"Unsupported messages type: {type(messages).__name__}")


# ============================================================================
# CONVERSATION VALIDATION AND HELPERS
# ============================================================================


def validate_conversation(
    messages: PromptInput,
    *,
    allow_pending_tool_calls: bool = False,
    allow_empty_messages: bool = False,
) -> list[Message]:
    """Normalise and structurally validate a conversation.

    Checks the rules providers enforce with unhelpful errors:

    * the conversation is not empty;
    * no system, developer or user message is empty, and no assistant message
      is completely empty (disable with ``allow_empty_messages``);
    * no tool call id is in flight twice at the same time (ids may be reused
      once answered; some providers do that);
    * every tool result answers a tool call that is still awaiting a result;
    * all results for an assistant turn arrive before any other message;
    * no tool call is left unanswered (unless ``allow_pending_tool_calls``, for
      validating a conversation *before* tools are executed).

    Raises:
        InvalidMessageError: A message cannot be interpreted.
        ConversationError: The conversation is structurally invalid.
    """
    normalized = coerce_messages(messages)

    if not normalized:
        raise ConversationError("The conversation is empty.")

    pending: dict[str, str] = {}

    for index, message in enumerate(normalized):
        if not allow_empty_messages and not isinstance(message, ToolMessage) and message.is_empty:
            raise ConversationError(f"Message {index}: the {message.role} message is empty.")

        if isinstance(message, ToolMessage):
            if message.tool_call_id not in pending:
                raise ConversationError(
                    f"Message {index}: tool result references unknown or already-answered "
                    f"tool call '{message.tool_call_id}'."
                )

            del pending[message.tool_call_id]
            continue

        if pending:
            raise ConversationError(
                f"Message {index}: results for tool calls {sorted(pending)} must precede a '{message.role}' message."
            )

        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                pending[call.id] = call.name

    if pending and not allow_pending_tool_calls:
        raise ConversationError(f"Tool calls without results: {sorted(pending)}.")

    return normalized


def split_system_messages(
    messages: PromptInput,
) -> tuple[list[SystemMessage | DeveloperMessage], list[Message]]:
    """Separate instruction messages from the rest of the conversation.

    Useful for adapters whose APIs take instructions as a top-level field
    (Anthropic ``system``, Gemini ``system_instruction``, Bedrock ``system``).
    """
    instructions: list[SystemMessage | DeveloperMessage] = []
    conversation: list[Message] = []

    for message in coerce_messages(messages):
        if isinstance(message, (SystemMessage, DeveloperMessage)):
            instructions.append(message)
        else:
            conversation.append(message)

    return instructions, conversation


# ============================================================================
# SERIALIZATION AND DISPLAY
# ============================================================================

# Keys omitted from the serialised form when empty.
_OMIT_WHEN_EMPTY = frozenset({"metadata", "provider_data", "citations", "tool_calls"})

# Keys whose values are Orqestra structure (safe to compact). Everything else
# (``arguments``, ``metadata``, ``provider_data``, ``ProviderPart.data``) is
# user or provider data and is copied through untouched.
_STRUCTURAL_LISTS = frozenset({"content", "tool_calls", "citations"})
_STRUCTURAL_DICTS = frozenset({"refusal", "cache_control"})


def _compact(node: dict[str, Any]) -> dict[str, Any]:
    """Drop ``None`` fields and empty optional containers from Orqestra structure.

    Deliberately does *not* recurse into free-form dicts: a tool argument that
    is legitimately ``None``, or a provider payload with a key called
    ``metadata``, must survive the round trip unchanged.
    """
    out: dict[str, Any] = {}

    for key, value in node.items():
        if value is None:
            continue

        if key in _OMIT_WHEN_EMPTY and not value:
            continue

        if key in _STRUCTURAL_LISTS and isinstance(value, list):
            value = [_compact(v) if isinstance(v, dict) else v for v in value]
        elif key in _STRUCTURAL_DICTS and isinstance(value, dict):
            value = _compact(value)

        out[key] = value

    return out


def message_to_dict(message: Message) -> dict[str, Any]:
    """Convert an Orqestra message into a JSON-safe, provider-neutral dict.

    Unset fields and empty ``metadata`` / ``provider_data`` / ``citations`` /
    ``tool_calls`` are omitted; the contents of free-form dicts (tool arguments,
    ``metadata``, ``provider_data``) are never altered. The output round-trips
    losslessly through ``coerce_message``. Provider adapters perform the final
    transformation for their API.
    """
    return _compact(message.model_dump(mode="json"))


def messages_to_dicts(messages: PromptInput) -> list[dict[str, Any]]:
    """Convert any supported message input into dictionaries (see ``message_to_dict``)."""
    return [message_to_dict(message) for message in coerce_messages(messages)]


def messages_from_dicts(messages: Sequence[Mapping[str, Any]]) -> list[Message]:
    """Reconstruct Orqestra messages from dictionaries (provider-style dicts accepted too)."""
    return [coerce_message(message) for message in messages]


def format_messages(messages: PromptInput, *, max_chars: int | None = 500) -> str:
    """Render a conversation as readable text (see ``BaseMessage.pretty``).

    This is for display. To get dictionaries use ``messages_to_dicts``.
    """
    return "\n".join(message.pretty(max_chars=max_chars) for message in coerce_messages(messages))
