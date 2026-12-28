# pyright: reportIncompatibleVariableOverride=false
# Subclasses narrow ``type`` to a Literal so pydantic can discriminate the unions.
# That is intentional and safe (the fields are frozen); pyright flags it only
# because it treats every attribute as mutable.
"""Events for the Orqestra SDK: what streams out of a model, and what happens in a run.

Two different families live here because they answer two different questions.

**Stream events** (``StreamEvent``) - *what is the model saying right now?*
    A provider adapter turns its wire format (OpenAI SSE chunks, Anthropic
    ``content_block_delta`` events, Gemini candidates, Ollama NDJSON ...) into
    this one vocabulary: ``TextDelta``, ``ReasoningDelta``, ``ToolCallStart`` /
    ``ToolCallDelta`` / ``ToolCallEnd``, ``UsageEvent``, ``StreamEnd`` ...
    Everything above the adapter (the client, the agent loop, a UI, the CLI)
    consumes only these. ``StreamAccumulator`` folds a stream back into a normal
    ``ChatResponse``, so streaming and non-streaming calls end in the same place.

**Lifecycle events** (``Event`` and its subclasses) - *what is the SDK doing?*
    ``run.started``, ``llm.request.completed``, ``tool.failed``,
    ``approval.requested`` ... Each carries run, step, trace and span ids. They are
    emitted on an ``EventBus``; the tracer, the SQLite store, the CLI and the
    cloud exporter are all just subscribers. One source of truth, many sinks.

Design rules
------------
* **Immutable and JSON-safe.** Every event is a frozen model that round-trips
  through ``event_to_dict`` / ``event_from_dict``. Payloads that can be huge
  (tool output, prompts) travel as clipped *previews*; full data belongs in the
  run journal, not in telemetry.
* **Telemetry never breaks the application.** A subscriber that raises is
  logged and counted; it cannot fail a run or stop other subscribers.
* **Forward compatible.** A reader that meets an event type it does not know
  (written by a newer Orqestra) returns an ``UnknownEvent`` instead of failing;
  one written with a newer *schema version* raises ``SchemaVersionError``.
* **Names follow OpenTelemetry GenAI** where one exists (``llm.request`` ->
  ``gen_ai.chat`` span), so the tracer maps events to spans without a lookup table.

This module imports only other ``core`` modules.
"""

from __future__ import annotations

import asyncio
import builtins
import fnmatch
import inspect
import json
import logging
import threading
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
)
from datetime import UTC, datetime
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    Self,
    TypedDict,
    TypeVar,
    Unpack,
    cast,
    get_args,
)

from pydantic import Field, TypeAdapter, ValidationError, field_validator

from .blocks import Citation, ContentItem, ReasoningPart, Refusal, TextPart
from .errors import (
    InvalidResponseError,
    OrqestraError,
    SchemaVersionError,
    SerializationError,
)
from .ids import new_event_id, new_request_id
from .messages import AIMessage, ToolCall
from .models import OrqestraModel
from .types import Attempt, ChatResponse, FinishReason, RoutingDecision, normalize_finish_reason
from .usage import Usage

_MISSING: Any = ...
"""Default shown in the static ``__init__`` signatures below: "not given" (never evaluated at runtime)."""

__all__ = [
    "EVENT_SCHEMA_VERSION",
    "EVENT_TYPES",
    "STREAM_EVENT_TYPES",
    "AnyEvent",
    "ApprovalRequested",
    "ApprovalResolved",
    "BudgetExceeded",
    "BudgetWarning",
    "CitationDelta",
    "CustomEvent",
    "ErrorInfo",
    "Event",
    "EventBus",
    "EventHandler",
    "EventLog",
    "GuardrailTriggered",
    "HookExecuted",
    "LLMFallbackTriggered",
    "LLMRequestCompleted",
    "LLMRequestFailed",
    "LLMRequestStarted",
    "LLMRetryScheduled",
    "LLMRouted",
    "LLMContent",
    "LLMTextDelta",
    "EXPLICIT_ONLY_EVENTS",
    "MessageAdded",
    "ReasoningDelta",
    "RefusalDelta",
    "RunCancelled",
    "RunCompleted",
    "RunFailed",
    "RunPaused",
    "RunResumed",
    "RunStarted",
    "StepCompleted",
    "StepFailed",
    "StepStarted",
    "StreamAccumulator",
    "StreamEnd",
    "StreamErrorEvent",
    "StreamEvent",
    "StreamRaw",
    "StreamStart",
    "Subscription",
    "TextDelta",
    "ToolCallDelta",
    "ToolCallEnd",
    "ToolCallStart",
    "ToolCompleted",
    "ToolFailed",
    "ToolOutcomeChecked",
    "ToolUndone",
    "HandoffOccurred",
    "ChainCompleted",
    "ChainStepCompleted",
    "KnowledgeIndexed",
    "KnowledgeSearched",
    "ToolRequested",
    "ToolStarted",
    "UnknownEvent",
    "UsageEvent",
    "UsageLike",
    "collect_stream",
    "event_from_dict",
    "event_from_json",
    "event_to_dict",
    "parse_stream_event",
    "preview",
]

logger = logging.getLogger("orqestra.events")

#: Version written into every lifecycle event. Bump when a field is removed or
#: changes meaning (adding an optional field does not need a bump).
EVENT_SCHEMA_VERSION = 1


def _utcnow() -> datetime:
    return datetime.now(UTC)


def preview(value: Any, limit: int = 500) -> str | None:
    """Clipped, single-string stand-in for any value, for telemetry payloads.

    ``None`` stays ``None``. Strings are used as they are; other values are
    JSON-encoded (falling back to ``str``). Text longer than ``limit`` is cut
    and annotated with how much was dropped.
    """
    if value is None:
        return None

    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)

    return text if len(text) <= limit else f"{text[:limit]}... [+{len(text) - limit} chars]"


# ============================================================================
# ERROR INFO
# ============================================================================


class ErrorInfo(OrqestraModel):
    """A serialisable description of an exception, for events and stored runs.

    Exceptions themselves are not stored (they hold tracebacks and raw provider
    objects); ``ErrorInfo`` keeps what a dashboard or a retry policy needs.
    Build one with ``ErrorInfo.from_exception(exc)``.
    """

    type: str
    code: str = "unexpected_error"
    message: str = ""
    retryable: bool = False
    fallback_eligible: bool = False
    status_code: int | None = None
    provider: str | None = None
    model: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_exception(cls, error: BaseException, *, message_limit: int = 1000) -> Self:
        """Describe any exception; Orqestra errors contribute their full detail."""
        status = getattr(error, "status_code", None)
        provider = getattr(error, "provider", None)
        model = getattr(error, "model", None)
        text = str(error) or type(error).__name__
        details: dict[str, Any] = {}

        if isinstance(error, OrqestraError):
            details = {
                key: value
                for key, value in error.to_dict().items()
                if key not in {"type", "code", "message", "retryable", "fallback_eligible"}
            }

        return cls(
            type=type(error).__name__,
            code=str(getattr(error, "code", "unexpected_error")),
            message=text if len(text) <= message_limit else f"{text[:message_limit]}... [+{len(text) - message_limit} chars]",
            retryable=bool(getattr(error, "retryable", False)),
            fallback_eligible=bool(getattr(error, "fallback_eligible", False)),
            status_code=status if isinstance(status, int) else None,
            provider=provider if isinstance(provider, str) and provider else None,
            model=model if isinstance(model, str) and model else None,
            details=details,
        )


# ============================================================================
# STREAM EVENTS
# ============================================================================


class _StreamModel(OrqestraModel):
    """Base for stream events. ``type`` is the discriminator."""

    type: str


class StreamStart(_StreamModel):
    """First event of a stream: what is answering."""

    type: Literal["stream.start"] = "stream.start"
    id: str | None = None
    model: str | None = None
    provider: str | None = None
    request_id: str | None = None
    provider_data: dict[str, Any] = Field(default_factory=dict)


class TextDelta(_StreamModel):
    """A piece of the reply text, as it arrives in a stream.

    Attributes:
        text: The new text.
        index: Which content block of the reply it belongs to (0 for most replies).

    Example:
        ```python
        import orqestra as oq

        for event in oq.LLM("openai:gpt-4o-mini").stream("Count to five."):
            if isinstance(event, oq.TextDelta):
                print(event.text, end="", flush=True)
        ```
    """

    type: Literal["text.delta"] = "text.delta"
    text: str
    index: int = Field(default=0, ge=0)


class ReasoningDelta(_StreamModel):
    """A piece of the model's reasoning, as it arrives in a stream, from models that show it.

    Attributes:
        text: The new reasoning text (empty when the provider hides it).
        index: Which content block it belongs to.
        signature: Opaque material some providers require on the next turn (Anthropic's thinking signature,
            Gemini's thought signature). Orqestra keeps it in the reply message for you.
        data: Encrypted reasoning (OpenAI), kept the same way.
        redacted: ``True`` when the provider withheld this reasoning.

    Example:
        ```python
        import orqestra as oq

        llm = oq.LLM("gemini:gemini-3.5-flash-lite")
        for event in llm.stream("Is 1001 a prime number?", reasoning="medium"):
            if isinstance(event, oq.ReasoningDelta):
                print("thinking:", event.text)
            elif isinstance(event, oq.TextDelta):
                print(event.text, end="")
        ```
    """

    type: Literal["reasoning.delta"] = "reasoning.delta"
    text: str = ""
    index: int = Field(default=0, ge=0)
    signature: str | None = Field(default=None, repr=False)
    data: str | None = Field(default=None, repr=False)
    redacted: bool = False


class RefusalDelta(_StreamModel):
    """A piece of a structured refusal."""

    type: Literal["refusal.delta"] = "refusal.delta"
    text: str


class CitationDelta(_StreamModel):
    """A citation for the text streamed so far."""

    type: Literal["citation.delta"] = "citation.delta"
    citation: Citation


class ToolCallStart(_StreamModel):
    """A tool call begins. ``index`` identifies it for the deltas that follow.

    ``id`` and ``name`` may be ``None`` if the provider sends them later (on the
    first ``ToolCallDelta``) or never (Gemini, Ollama: the id is generated).
    """

    type: Literal["tool_call.start"] = "tool_call.start"
    index: int = Field(default=0, ge=0)
    id: str | None = None
    name: str | None = None
    call_type: Literal["function", "mcp", "custom", "builtin"] = "function"


class ToolCallDelta(_StreamModel):
    """A fragment of a tool call's JSON arguments (concatenate in order).

    Providers that send a whole call at once (Gemini) emit one start and one
    delta holding the complete JSON.
    """

    type: Literal["tool_call.delta"] = "tool_call.delta"
    index: int = Field(default=0, ge=0)
    arguments: str = ""
    id: str | None = None
    name: str | None = None


class ToolCallEnd(_StreamModel):
    """The tool call at ``index`` is complete (optional; the end of the stream also closes it)."""

    type: Literal["tool_call.end"] = "tool_call.end"
    index: int = Field(default=0, ge=0)


class UsageEvent(_StreamModel):
    """Token usage reported mid-stream.

    ``cumulative=True`` (the usual case: Anthropic ``message_delta``, OpenAI
    ``stream_options.include_usage``) means the numbers are totals so far, so
    the accumulator keeps the largest value per field. ``cumulative=False``
    means they are increments and are added.
    """

    type: Literal["usage"] = "usage"
    usage: Usage
    cumulative: bool = True

    if TYPE_CHECKING:
        # Static signature: ``usage`` may be a provider usage dict (normalised at runtime).
        def __init__(self, *, usage: UsageLike, cumulative: bool = _MISSING) -> None: ...

    @field_validator("usage", mode="before")
    @classmethod
    def _coerce_usage(cls, value: Any) -> Any:
        return Usage.coerce(value)


class StreamEnd(_StreamModel):
    """Last event of a successful stream."""

    type: Literal["stream.end"] = "stream.end"
    finish_reason: FinishReason = "stop"
    usage: Usage | None = None
    provider_data: dict[str, Any] = Field(default_factory=dict)

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            finish_reason: FinishReason = _MISSING,
            usage: UsageLike = _MISSING,
            provider_data: dict[str, Any] = _MISSING,
        ) -> None: ...

    @field_validator("usage", mode="before")
    @classmethod
    def _coerce_usage(cls, value: Any) -> Any:
        return None if value is None else Usage.coerce(value)


class StreamErrorEvent(_StreamModel):
    """The provider reported an error inside the stream (after it had started)."""

    type: Literal["stream.error"] = "stream.error"
    error: ErrorInfo


class StreamRaw(_StreamModel):
    """An unmapped provider event, passed through for debugging. Consumers may ignore it."""

    type: Literal["stream.raw"] = "stream.raw"
    data: dict[str, Any] = Field(default_factory=dict)


StreamEvent = Annotated[
    StreamStart
    | TextDelta
    | ReasoningDelta
    | RefusalDelta
    | CitationDelta
    | ToolCallStart
    | ToolCallDelta
    | ToolCallEnd
    | UsageEvent
    | StreamEnd
    | StreamErrorEvent
    | StreamRaw,
    Field(discriminator="type"),
]
"""Any stream event. Use as an annotation (``AsyncIterator[StreamEvent]``); use the
concrete classes (``TextDelta``) with ``isinstance``."""

_STREAM_ADAPTER: TypeAdapter[Any] = TypeAdapter(StreamEvent)

#: The concrete stream-event classes, keyed by their ``type`` string.
STREAM_EVENT_TYPES: dict[str, type[_StreamModel]] = {
    cast("str", cls.model_fields["type"].default): cls
    for cls in cast("tuple[type[_StreamModel], ...]", get_args(get_args(StreamEvent)[0]))
}


def parse_stream_event(data: Mapping[str, Any]) -> _StreamModel:
    """Build a stream event from its dict form (the inverse of ``event.to_dict()``).

    Raises:
        SerializationError: The data is not a valid stream event.
    """
    try:
        return cast("_StreamModel", _STREAM_ADAPTER.validate_python(dict(data)))
    except ValidationError as exc:
        raise SerializationError(f"Invalid stream event: {exc.error_count()} error(s).", record_type="stream_event", raw_error=exc) from exc


# ----------------------------------------------------------------------
# Folding a stream into a response
# ----------------------------------------------------------------------

_USAGE_INT_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "input_audio_tokens",
    "output_audio_tokens",
)


def _merge_usage(current: Usage, new: Usage, *, cumulative: bool) -> Usage:
    if not cumulative:
        return current + new

    values = {name: max(getattr(current, name), getattr(new, name)) for name in _USAGE_INT_FIELDS}
    costs = [c for c in (current.cost_usd, new.cost_usd) if c is not None]

    return Usage(**values, cost_usd=max(costs) if costs else None, provider_data=new.provider_data or current.provider_data)


class _Segment:
    """A run of same-kind content being assembled (text, reasoning or refusal)."""

    __slots__ = ("buffer", "citations", "data", "index", "kind", "redacted", "signature")

    def __init__(self, kind: str, index: int) -> None:
        self.kind = kind
        self.index = index
        self.buffer: list[str] = []
        self.signature: str | None = None
        self.data: str | None = None
        self.redacted = False
        self.citations: list[Citation] = []


class _PartialCall:
    __slots__ = ("arguments", "call_type", "closed", "id", "index", "name")

    def __init__(self, index: int) -> None:
        self.index = index
        self.id: str | None = None
        self.name: str | None = None
        self.arguments: list[str] = []
        self.call_type: Literal["function", "mcp", "custom", "builtin"] = "function"
        self.closed = False


class StreamAccumulator:
    """Folds stream events into one ``ChatResponse``.

    Streaming and non-streaming calls must end in the same object, so the client
    feeds every event through an accumulator while it yields them to the caller.

    Example:
        >>> acc = StreamAccumulator()
        >>> async for event in provider.stream(request):
        ...     acc.add(event)
        ...     if isinstance(event, TextDelta):
        ...         print(event.text, end="")
        >>> response = acc.to_response()

    Notes:
        * Content keeps provider order (reasoning before text).
        * A tool call whose arguments are not valid JSON (a truncated stream, a
          model mistake) is recorded with ``parse_error`` rather than raised;
          check ``ToolCall.arguments_valid``.
        * ``finish_reason`` is normalised: a stream that ended with plain
          ``stop`` but contains tool calls is reported as ``tool_calls``.
    """

    def __init__(self) -> None:
        self._segments: list[_Segment] = []
        self._calls: dict[int, _PartialCall] = {}
        self._usage = Usage()
        self._finish: FinishReason | None = None
        self._error: ErrorInfo | None = None
        self._start: StreamStart | None = None
        self._provider_data: dict[str, Any] = {}
        self._events = 0

    # ------------------------------------------------------------- feeding
    def add(self, event: _StreamModel) -> None:
        """Process one event. Unknown event types are ignored."""
        self._events += 1

        if isinstance(event, TextDelta):
            self._segment("text", event.index).buffer.append(event.text)
        elif isinstance(event, ReasoningDelta):
            seg = self._segment("reasoning", event.index)
            seg.buffer.append(event.text)
            seg.signature = event.signature or seg.signature
            seg.data = event.data or seg.data
            seg.redacted = seg.redacted or event.redacted
        elif isinstance(event, RefusalDelta):
            self._segment("refusal", 0).buffer.append(event.text)
        elif isinstance(event, CitationDelta):
            self._segment("text", 0, reuse=True).citations.append(event.citation)
        elif isinstance(event, ToolCallStart):
            call = self._call(event.index)
            call.id = event.id or call.id
            call.name = event.name or call.name
            call.call_type = event.call_type
        elif isinstance(event, ToolCallDelta):
            call = self._call(event.index)
            call.id = event.id or call.id
            call.name = event.name or call.name

            if event.arguments:
                call.arguments.append(event.arguments)
        elif isinstance(event, ToolCallEnd):
            self._call(event.index).closed = True
        elif isinstance(event, UsageEvent):
            self._usage = _merge_usage(self._usage, event.usage, cumulative=event.cumulative)
        elif isinstance(event, StreamStart):
            self._start = event
        elif isinstance(event, StreamEnd):
            self._finish = event.finish_reason
            self._provider_data.update(event.provider_data)

            if event.usage is not None:
                self._usage = _merge_usage(self._usage, event.usage, cumulative=True)
        elif isinstance(event, StreamErrorEvent):
            self._error = event.error

    def feed(self, events: Iterable[_StreamModel]) -> Self:
        """Process many events; returns ``self`` for chaining."""
        for event in events:
            self.add(event)

        return self

    def _segment(self, kind: str, index: int, *, reuse: bool = False) -> _Segment:
        if self._segments:
            last = self._segments[-1]

            if last.kind == kind and (reuse or last.index == index):
                return last

        if reuse:  # citation before any text: start a text segment
            kind = "text"

        segment = _Segment(kind, index)
        self._segments.append(segment)

        return segment

    def _call(self, index: int) -> _PartialCall:
        call = self._calls.get(index)

        if call is None:
            call = self._calls[index] = _PartialCall(index)

        return call

    # --------------------------------------------------------------- views
    @property
    def text(self) -> str:
        """All reply text so far."""
        return "".join("".join(s.buffer) for s in self._segments if s.kind == "text")

    @property
    def reasoning(self) -> str:
        """All reasoning text so far."""
        return "".join("".join(s.buffer) for s in self._segments if s.kind == "reasoning")

    @property
    def usage(self) -> Usage:
        return self._usage

    @property
    def done(self) -> bool:
        """True once a ``StreamEnd`` was seen."""
        return self._finish is not None

    @property
    def error(self) -> ErrorInfo | None:
        """The in-stream error, if the provider reported one."""
        return self._error

    @property
    def is_partial(self) -> bool:
        """True if the stream ended in an error or never reached ``StreamEnd``."""
        return self._error is not None or not self.done

    @property
    def event_count(self) -> int:
        return self._events

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Tool calls assembled so far (arguments may still be incomplete)."""
        return [self._build_call(call) for _, call in sorted(self._calls.items())]

    @property
    def finish_reason(self) -> FinishReason:
        if self._error is not None and self._finish is None:
            return "error"

        raw = self._finish or "other"

        return normalize_finish_reason(raw, has_tool_calls=bool(self._calls)) if raw in {"stop", "other"} else raw

    def _build_call(self, call: _PartialCall) -> ToolCall:
        if not call.name:
            raise InvalidResponseError(
                f"The stream contained a tool call (index {call.index}) with no name.",
                provider=self._start.provider or "" if self._start else "",
            )

        arguments = "".join(call.arguments).strip()
        extra: dict[str, Any] = {"type": call.call_type}

        if call.id:
            extra["id"] = call.id

        return ToolCall.from_arguments(call.name, arguments or None, **extra)

    # ------------------------------------------------------------- results
    def to_message(self) -> AIMessage:
        """The assistant message built from the stream so far."""
        parts: list[ContentItem] = []
        refusal: Refusal | None = None

        for segment in self._segments:
            text = "".join(segment.buffer)

            if segment.kind == "text" and (text or segment.citations):
                parts.append(TextPart(text=text, citations=segment.citations))
            elif segment.kind == "reasoning" and (text or segment.signature or segment.data):
                parts.append(
                    ReasoningPart(
                        text=text or None,
                        signature=segment.signature,
                        data=segment.data,
                        redacted=segment.redacted,
                    )
                )
            elif segment.kind == "refusal" and text:
                refusal = Refusal(reason=text)

        return AIMessage(parts or "", tool_calls=self.tool_calls, refusal=refusal)

    def to_response(
        self,
        *,
        model: str | None = None,
        provider: str | None = None,
        request_id: str | None = None,
        latency_ms: float | None = None,
        attempts: list[Attempt] | None = None,
    ) -> ChatResponse:
        """Build the final ``ChatResponse``.

        ``model`` / ``provider`` default to what ``StreamStart`` reported.

        Raises:
            InvalidResponseError: The model or provider is unknown (nothing
                supplied and no ``StreamStart`` seen), or a tool call has no name.
        """
        start = self._start
        model = model or (start.model if start else None)
        provider = provider or (start.provider if start else None)

        if not model or not provider:
            raise InvalidResponseError(
                "Cannot build a response from a stream with no model/provider: pass them to to_response() "
                "or have the adapter emit a StreamStart."
            )

        return ChatResponse(
            id=start.id if start else None,
            request_id=request_id or (start.request_id if start and start.request_id else None) or new_request_id(),
            model=model,
            provider=provider,
            message=self.to_message(),
            finish_reason=self.finish_reason,
            usage=self._usage,
            attempts=attempts or [],
            latency_ms=latency_ms,
            provider_data={**(start.provider_data if start else {}), **self._provider_data},
        )


async def collect_stream(
    stream: AsyncIterator[_StreamModel],
    *,
    model: str | None = None,
    provider: str | None = None,
) -> ChatResponse:
    """Consume a stream and return the assembled ``ChatResponse``.

    Raises:
        InvalidResponseError: Model/provider unknown (see ``to_response``).
    """
    accumulator = StreamAccumulator()

    async for event in stream:
        accumulator.add(event)

    return accumulator.to_response(model=model, provider=provider)


class _EventContext(TypedDict, total=False):
    """Keyword arguments every lifecycle event accepts (for static type checking only)."""

    event_id: str
    timestamp: datetime
    sequence: int | None
    run_id: str | None
    step_id: str | None
    session_id: str | None
    trace_id: str | None
    span_id: str | None
    parent_span_id: str | None
    agent: str | None
    attributes: dict[str, Any]
    schema_version: int


UsageLike = Usage | Mapping[str, Any] | None
"""What an event's ``usage`` accepts: a ``Usage``, a provider usage dict, or ``None``."""


# ============================================================================
# LIFECYCLE EVENTS
# ============================================================================


class Event(OrqestraModel):
    """Base class of every lifecycle event.

    Attributes:
        event_id: Unique, time-sortable id (``evt_...``).
        type: Dotted name, e.g. ``"llm.request.completed"``. Subclasses fix it.
        timestamp: When it happened (UTC).
        sequence: Order within a run, assigned by the ``EventBus``.
        run_id, step_id, session_id: What the event belongs to.
        trace_id, span_id, parent_span_id: W3C trace context.
        agent: Name of the agent or flow that produced it.
        attributes: Free-form labels (tenant, environment, user id ...).
        schema_version: See ``EVENT_SCHEMA_VERSION``.
    """

    event_id: str = Field(default_factory=new_event_id)
    type: str
    timestamp: datetime = Field(default_factory=_utcnow)
    sequence: int | None = Field(default=None, ge=0)
    run_id: str | None = None
    step_id: str | None = None
    session_id: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    parent_span_id: str | None = None
    agent: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    schema_version: int = Field(default=EVENT_SCHEMA_VERSION, ge=1)

    #: Payload fields shown by ``summary()``.
    _summary_fields: ClassVar[tuple[str, ...]] = ()

    def summary(self) -> str:
        """One line for terminals and logs: ``llm.request.completed run=run_... model=gpt-5``."""
        bits = [self.type]

        if self.run_id:
            bits.append(f"run={self.run_id}")

        for name in self._summary_fields:
            value = getattr(self, name, None)

            if value is not None and value != "":
                bits.append(f"{name}={value}")

        return " ".join(bits)

    def matches(self, *patterns: str | builtins.type[Event]) -> bool:
        """True if this event's type matches any pattern (a class, a type string or a glob like ``"llm.*"``)."""
        return any(_pattern_matches(_pattern_text(p), self.type) for p in patterns)


def _type_of(cls: type[OrqestraModel]) -> str:
    default = cls.model_fields["type"].default

    return default if isinstance(default, str) else ""


def _pattern_text(pattern: str | type[Event]) -> str:
    return pattern if isinstance(pattern, str) else _type_of(pattern)


def _pattern_matches(pattern: str, event_type: str) -> bool:
    return pattern == event_type or fnmatch.fnmatchcase(event_type, pattern)


def _coerce_usage_value(value: Any) -> Any:
    return Usage.coerce(value)


# ------------------------------------------------------------------ runs


class RunStarted(Event):
    """An agent or flow run began."""

    type: Literal["run.started"] = "run.started"
    name: str | None = None
    kind: Literal["agent", "flow", "chat", "other"] = "agent"
    input_preview: str | None = None
    model: str | None = None
    resumed: bool = False
    _summary_fields: ClassVar[tuple[str, ...]] = ("name", "kind", "model")


class RunCompleted(Event):
    """A run finished successfully."""

    type: Literal["run.completed"] = "run.completed"
    output_preview: str | None = None
    usage: Usage = Field(default_factory=Usage)
    iterations: int = Field(default=0, ge=0)
    duration_ms: float | None = Field(default=None, ge=0)
    finish_reason: FinishReason = "stop"

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            output_preview: str | None = _MISSING,
            usage: UsageLike = _MISSING,
            iterations: int = _MISSING,
            duration_ms: float | None = _MISSING,
            finish_reason: FinishReason = _MISSING,
            **context: Unpack[_EventContext],
        ) -> None: ...
    _summary_fields: ClassVar[tuple[str, ...]] = ("iterations", "duration_ms")

    @field_validator("usage", mode="before")
    @classmethod
    def _coerce_usage(cls, value: Any) -> Any:
        return _coerce_usage_value(value)


class RunFailed(Event):
    """A run ended with an error."""

    type: Literal["run.failed"] = "run.failed"
    error: ErrorInfo
    usage: Usage = Field(default_factory=Usage)
    duration_ms: float | None = Field(default=None, ge=0)

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            error: ErrorInfo,
            usage: UsageLike = _MISSING,
            duration_ms: float | None = _MISSING,
            **context: Unpack[_EventContext],
        ) -> None: ...

    @field_validator("usage", mode="before")
    @classmethod
    def _coerce_usage(cls, value: Any) -> Any:
        return _coerce_usage_value(value)

    def summary(self) -> str:
        return f"{super().summary()} error={self.error.code}"


class RunCancelled(Event):
    """A run was cancelled (by the caller, a timeout, or a budget)."""

    type: Literal["run.cancelled"] = "run.cancelled"
    reason: str | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("reason",)


class RunPaused(Event):
    """A run stopped to wait (for an approval, an external event or a schedule)."""

    type: Literal["run.paused"] = "run.paused"
    reason: str | None = None
    approval_id: str | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("reason", "approval_id")


class RunResumed(Event):
    """A paused or crashed run continued, possibly in a different process."""

    type: Literal["run.resumed"] = "run.resumed"
    from_step: int | None = Field(default=None, ge=0)
    replayed_steps: int = Field(default=0, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("from_step", "replayed_steps")


# ----------------------------------------------------------------- steps


class StepStarted(Event):
    """One step of a run began (one loop iteration, one flow node)."""

    type: Literal["step.started"] = "step.started"
    step_type: Literal["llm", "tool", "agent", "flow", "retrieval", "guardrail", "other"] = "other"
    name: str | None = None
    index: int | None = Field(default=None, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("step_type", "name", "index")


class StepCompleted(Event):
    """A step finished successfully."""

    type: Literal["step.completed"] = "step.completed"
    step_type: Literal["llm", "tool", "agent", "flow", "retrieval", "guardrail", "other"] = "other"
    name: str | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    cached: bool = False
    _summary_fields: ClassVar[tuple[str, ...]] = ("step_type", "name", "duration_ms")


class StepFailed(Event):
    """A step failed."""

    type: Literal["step.failed"] = "step.failed"
    step_type: Literal["llm", "tool", "agent", "flow", "retrieval", "guardrail", "other"] = "other"
    name: str | None = None
    error: ErrorInfo
    duration_ms: float | None = Field(default=None, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("step_type", "name")


# ------------------------------------------------------------ llm requests


class LLMRequestStarted(Event):
    """A model call began (one per request, however many attempts it takes)."""

    type: Literal["llm.request.started"] = "llm.request.started"
    request_id: str
    provider: str | None = None
    model: str | None = None
    message_count: int = Field(default=0, ge=0)
    tool_count: int = Field(default=0, ge=0)
    streaming: bool = False
    _summary_fields: ClassVar[tuple[str, ...]] = ("provider", "model")


class LLMRequestCompleted(Event):
    """A model call succeeded."""

    type: Literal["llm.request.completed"] = "llm.request.completed"
    request_id: str
    provider: str
    model: str
    finish_reason: FinishReason = "stop"
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float | None = Field(default=None, ge=0)
    attempts: int = Field(default=1, ge=1)
    fallback_used: bool = False
    response_preview: str | None = None

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            request_id: str,
            provider: str,
            model: str,
            finish_reason: FinishReason = _MISSING,
            usage: UsageLike = _MISSING,
            latency_ms: float | None = _MISSING,
            attempts: int = _MISSING,
            fallback_used: bool = _MISSING,
            response_preview: str | None = _MISSING,
            **context: Unpack[_EventContext],
        ) -> None: ...
    _summary_fields: ClassVar[tuple[str, ...]] = ("provider", "model", "finish_reason", "latency_ms")

    @field_validator("usage", mode="before")
    @classmethod
    def _coerce_usage(cls, value: Any) -> Any:
        return _coerce_usage_value(value)

    @classmethod
    def from_response(cls, response: ChatResponse, **context: Any) -> Self:
        """Build from a ``ChatResponse`` (extra keyword arguments set context fields)."""
        return cls(
            request_id=response.request_id,
            provider=response.provider,
            model=response.model,
            finish_reason=response.finish_reason,
            usage=response.usage,
            latency_ms=response.latency_ms,
            attempts=max(len(response.attempts), 1),
            fallback_used=response.fallback_used,
            response_preview=preview(response.text, 300),
            **context,
        )


class LLMRequestFailed(Event):
    """A model call failed after every retry and fallback."""

    type: Literal["llm.request.failed"] = "llm.request.failed"
    request_id: str
    provider: str | None = None
    model: str | None = None
    error: ErrorInfo
    attempts: int = Field(default=1, ge=1)
    latency_ms: float | None = Field(default=None, ge=0)

    def summary(self) -> str:
        return f"{super().summary()} error={self.error.code}"


class LLMRouted(Event):
    """The router chose which models a request may try, and in what order."""

    type: Literal["llm.routed"] = "llm.routed"
    request_id: str
    chosen: str | None = None
    decision: RoutingDecision
    _summary_fields: ClassVar[tuple[str, ...]] = ("chosen",)


class LLMRetryScheduled(Event):
    """A failed attempt will be retried on the same target after a delay."""

    type: Literal["llm.retry.scheduled"] = "llm.retry.scheduled"
    request_id: str
    provider: str
    model: str
    attempt: int = Field(ge=1)
    delay_ms: float = Field(default=0.0, ge=0)
    error: ErrorInfo
    _summary_fields: ClassVar[tuple[str, ...]] = ("provider", "model", "attempt", "delay_ms")


class LLMFallbackTriggered(Event):
    """The router gave up on one target and moved to the next."""

    type: Literal["llm.fallback.triggered"] = "llm.fallback.triggered"
    request_id: str
    from_target: str
    to_target: str
    error: ErrorInfo
    _summary_fields: ClassVar[tuple[str, ...]] = ("from_target", "to_target")


# ------------------------------------------------------------------ tools


class ToolRequested(Event):
    """The model asked for a tool call (before permission checks and execution)."""

    type: Literal["tool.requested"] = "tool.requested"
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = None
    arguments_valid: bool = True
    _summary_fields: ClassVar[tuple[str, ...]] = ("tool_name", "call_id")


class ToolStarted(Event):
    """A tool began executing."""

    type: Literal["tool.started"] = "tool.started"
    call_id: str
    tool_name: str
    attempt: int = Field(default=1, ge=1)
    _summary_fields: ClassVar[tuple[str, ...]] = ("tool_name", "call_id", "attempt")


class ToolCompleted(Event):
    """A tool returned. ``is_error`` marks a result that reports a problem to the model."""

    type: Literal["tool.completed"] = "tool.completed"
    call_id: str
    tool_name: str
    result_preview: str | None = None
    is_error: bool = False
    duration_ms: float | None = Field(default=None, ge=0)
    cached: bool = False
    cost_usd: float | None = None  # what a paid tool reported (``ToolOutput.cost_usd``); None when it costs nothing or is unknown
    _summary_fields: ClassVar[tuple[str, ...]] = ("tool_name", "call_id", "duration_ms")


class ToolFailed(Event):
    """A tool raised and no result could be produced."""

    type: Literal["tool.failed"] = "tool.failed"
    call_id: str
    tool_name: str
    error: ErrorInfo
    attempt: int = Field(default=1, ge=1)
    will_retry: bool = False
    duration_ms: float | None = Field(default=None, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("tool_name", "call_id", "attempt")


class ToolOutcomeChecked(Event):
    """Orqestra found out whether a side-effecting tool call had acted, before deciding to run it (again).

    ``source`` is ``check`` when the tool's own check function was asked, ``store``
    when the idempotency store already knew (the action completed earlier: its first
    result is given back and the tool does not run). ``outcome``: ``done``,
    ``not_done`` (safe to run, with the same idempotency key) or ``unknown`` (the run
    stops with ``ToolOutcomeUnknownError``).
    """

    type: Literal["tool.outcome_checked"] = "tool.outcome_checked"
    call_id: str
    tool_name: str
    idempotency_key: str
    outcome: Literal["done", "not_done", "unknown"]
    source: Literal["check", "store"] = "check"
    reason: str | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("tool_name", "outcome", "source")


class ToolUndone(Event):
    """A completed side effect was reversed with its tool's ``undo`` function (or the undo failed: ``ok=False``)."""

    type: Literal["tool.undone"] = "tool.undone"
    call_id: str
    tool_name: str
    idempotency_key: str
    ok: bool = True
    error: ErrorInfo | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("tool_name", "ok")


# ------------------------------------------------------------------ agents


class HandoffOccurred(Event):
    """One agent handed the conversation to another (``from_agent`` to ``to_agent``), with the payload it passed."""

    type: Literal["agent.handoff"] = "agent.handoff"
    from_agent: str
    to_agent: str
    call_id: str | None = None
    payload_preview: str | None = None
    history: Literal["full", "none"] = "full"
    _summary_fields: ClassVar[tuple[str, ...]] = ("from_agent", "to_agent")


# --------------------------------------------------------------- approvals


class ApprovalRequested(Event):
    """A human decision is needed before a tool call may run."""

    type: Literal["approval.requested"] = "approval.requested"
    approval_id: str
    call_id: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None
    expires_at: datetime | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("approval_id", "tool_name")


class ApprovalResolved(Event):
    """An approval request was answered (or timed out)."""

    type: Literal["approval.resolved"] = "approval.resolved"
    approval_id: str
    decision: Literal["approved", "rejected", "modified", "expired"]
    decided_by: str | None = None
    reason: str | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("approval_id", "decision", "decided_by")


# ---------------------------------------------------------- policy & budget


class GuardrailTriggered(Event):
    """A guardrail inspected content and acted on it."""

    type: Literal["guardrail.triggered"] = "guardrail.triggered"
    guardrail: str
    stage: Literal["input", "output", "tool_input", "tool_output"] = "input"
    action: Literal["allow", "block", "redact", "warn"] = "warn"
    detail: str | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("guardrail", "stage", "action")


class HookExecuted(Event):
    """A hook changed something or failed. Hooks that did nothing are not reported.

    ``action`` is what the hook asked for (``replace``, ``short_circuit``,
    ``block``, ``recover``) or ``error`` when it crashed or timed out.
    """

    type: Literal["hook.executed"] = "hook.executed"
    hook: str
    point: str
    action: Literal["replace", "short_circuit", "block", "recover", "error"]
    duration_ms: float | None = Field(default=None, ge=0)
    detail: str | None = None
    error: ErrorInfo | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("hook", "point", "action")


class BudgetWarning(Event):
    """Spending reached a warning threshold."""

    type: Literal["budget.warning"] = "budget.warning"
    scope: str = "run"
    limit_usd: float = Field(ge=0)
    spent_usd: float = Field(ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("scope", "spent_usd", "limit_usd")


class BudgetExceeded(Event):
    """A budget limit was hit; the run is stopped."""

    type: Literal["budget.exceeded"] = "budget.exceeded"
    scope: str = "run"
    limit_usd: float = Field(ge=0)
    spent_usd: float = Field(ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("scope", "spent_usd", "limit_usd")


# -------------------------------------------------------------- messages


class MessageAdded(Event):
    """A message joined the conversation of a run."""

    type: Literal["message.added"] = "message.added"
    role: str
    message_id: str | None = None
    preview: str | None = None
    _summary_fields: ClassVar[tuple[str, ...]] = ("role",)


# ------------------------------------------------------------- extensibility


class LLMTextDelta(Event):
    """A piece of a model's reply (or of its readable reasoning) as it streams, for live views.

    High volume, so it is opt-in: it is delivered only to subscribers that name ``"llm.text.delta"`` (or this class)
    exactly, never to wildcard subscribers such as recorders and trace exporters, and nothing emits it while no one
    asks (``EventBus.asks_for``). While someone does, agents stream their model calls so every agent can be watched.
    """

    type: Literal["llm.text.delta"] = "llm.text.delta"
    request_id: str
    text: str
    reasoning: bool = False
    _summary_fields: ClassVar[tuple[str, ...]] = ("request_id",)


class LLMContent(Event):
    """What one model call was given and what it answered, in full, for trace stores that keep content.

    Opt-in like ``LLMTextDelta``: delivered only to subscribers that name ``"llm.content"`` exactly, and emitted only
    while one does, so a run that is not traced in full never builds these copies. Secrets are not removed here: the
    subscriber redacts before storing (``oq.observability.trace`` does).
    """

    type: Literal["llm.content"] = "llm.content"
    request_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    settings: dict[str, Any] = Field(default_factory=dict)
    output: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    _summary_fields: ClassVar[tuple[str, ...]] = ("request_id",)


#: Event types delivered only to subscribers that name them exactly (see ``LLMTextDelta``).
EXPLICIT_ONLY_EVENTS: frozenset[str] = frozenset({"llm.text.delta", "llm.content"})


class KnowledgeIndexed(Event):
    """Documents were added to a knowledge base: how many, how many chunks were embedded, and what it cost.

    ``unchanged`` counts documents already indexed with the same text (nothing was embedded for them); ``skipped``
    lists sources that could not be read, with the reason, so a folder import never loses files silently.
    """

    type: Literal["knowledge.indexed"] = "knowledge.indexed"
    knowledge: str
    store: str
    documents: int = Field(default=0, ge=0)
    chunks: int = Field(default=0, ge=0)
    unchanged: int = Field(default=0, ge=0)
    skipped: list[str] = Field(default_factory=list)
    embedding_model: str | None = None
    cost_usd: float | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("knowledge", "documents", "chunks")


class KnowledgeSearched(Event):
    """One search of a knowledge base: the mode, and each hit's chunk id, source and score.

    The question itself is not in the event (it may hold personal data); ``query_chars`` gives its length.
    """

    type: Literal["knowledge.searched"] = "knowledge.searched"
    knowledge: str
    store: str
    mode: str
    k: int = Field(ge=1)
    query_chars: int = Field(default=0, ge=0)
    hits: list[dict[str, Any]] = Field(default_factory=list)
    embedding_model: str | None = None
    cost_usd: float | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("knowledge", "mode", "k")


class ChainStepCompleted(Event):
    """One step of a chain finished (or failed): which step, how long it took, and the error if it failed.

    Inputs and outputs are not in the event (they may hold personal data); the model calls and searches a step makes
    emit their own events.
    """

    type: Literal["chain.step"] = "chain.step"
    chain: str
    step: str
    index: int = Field(ge=0)
    ok: bool = True
    error: str | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("chain", "step", "ok")


class ChainCompleted(Event):
    """A chain finished one input: how many steps ran, whether it succeeded, how long it took."""

    type: Literal["chain.completed"] = "chain.completed"
    chain: str
    steps: int = Field(ge=0)
    ok: bool = True
    error: str | None = None
    streamed: bool = False
    duration_ms: float | None = Field(default=None, ge=0)
    _summary_fields: ClassVar[tuple[str, ...]] = ("chain", "steps", "ok")


class CustomEvent(Event):
    """An application-defined event. ``name`` identifies it; ``data`` is JSON-safe payload."""

    type: Literal["custom"] = "custom"
    name: str
    data: dict[str, Any] = Field(default_factory=dict)
    _summary_fields: ClassVar[tuple[str, ...]] = ("name",)


class UnknownEvent(Event):
    """An event of a type this version does not know (written by a newer Orqestra).

    Returned by ``event_from_dict`` so old readers can still list and forward
    new records. ``original_type`` is the type string; ``payload`` the rest.
    """

    type: Literal["unknown"] = "unknown"
    original_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    _summary_fields: ClassVar[tuple[str, ...]] = ("original_type",)


AnyEvent = Annotated[
    RunStarted
    | RunCompleted
    | RunFailed
    | RunCancelled
    | RunPaused
    | RunResumed
    | StepStarted
    | StepCompleted
    | StepFailed
    | LLMRequestStarted
    | LLMRequestCompleted
    | LLMRequestFailed
    | LLMRouted
    | LLMRetryScheduled
    | LLMFallbackTriggered
    | ToolRequested
    | ToolStarted
    | ToolCompleted
    | ToolFailed
    | ToolOutcomeChecked
    | ToolUndone
    | HandoffOccurred
    | ApprovalRequested
    | ApprovalResolved
    | GuardrailTriggered
    | HookExecuted
    | BudgetWarning
    | BudgetExceeded
    | MessageAdded
    | LLMTextDelta
    | LLMContent
    | KnowledgeIndexed
    | KnowledgeSearched
    | ChainStepCompleted
    | ChainCompleted
    | CustomEvent
    | UnknownEvent,
    Field(discriminator="type"),
]
"""Any lifecycle event, for annotations. Use the concrete classes with ``isinstance``."""

_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(AnyEvent)

#: Every concrete lifecycle-event class, keyed by its ``type`` string.
EVENT_TYPES: dict[str, type[Event]] = {
    _type_of(cls): cls for cls in cast("tuple[type[Event], ...]", get_args(get_args(AnyEvent)[0]))
}


# ----------------------------------------------------------------------
# (De)serialisation
# ----------------------------------------------------------------------


def event_to_dict(event: Event) -> dict[str, Any]:
    """JSON-safe dict for an event (timestamps as ISO strings)."""
    return event.to_dict(mode="json")


def event_from_dict(data: Mapping[str, Any]) -> Event:
    """Rebuild an event from ``event_to_dict`` output.

    * An unknown ``type`` becomes an ``UnknownEvent`` (forward compatibility).
    * A ``schema_version`` newer than this install supports raises
      ``SchemaVersionError`` instead of guessing at the fields.

    Raises:
        SchemaVersionError: The record is from a newer schema.
        SerializationError: The data is not a valid event.
    """
    if not isinstance(data, Mapping):
        raise SerializationError(f"An event must be a mapping, got {type(data).__name__}.", record_type="event")

    version = data.get("schema_version", 1)

    if isinstance(version, int) and version > EVENT_SCHEMA_VERSION:
        raise SchemaVersionError(record_type="event", found=version, supported=EVENT_SCHEMA_VERSION)

    event_type = data.get("type")

    if not isinstance(event_type, str):
        raise SerializationError("An event needs a string 'type'.", record_type="event")

    payload = dict(data)

    try:
        if event_type not in EVENT_TYPES:
            known = set(Event.model_fields) - {"type"}
            base = {key: value for key, value in payload.items() if key in known}
            rest = {key: value for key, value in payload.items() if key not in known and key != "type"}

            return UnknownEvent(**base, original_type=event_type, payload=rest)

        return cast("Event", _EVENT_ADAPTER.validate_python(payload))
    except ValidationError as exc:
        raise SerializationError(
            f"Invalid {event_type!r} event: {exc.error_count()} error(s): {exc.errors()[0]['msg']}",
            record_type="event",
            raw_error=exc,
        ) from exc


def event_from_json(data: str | bytes | bytearray) -> Event:
    """Rebuild an event from JSON text. See ``event_from_dict``."""
    try:
        parsed = json.loads(data)
    except (ValueError, TypeError) as exc:
        raise SerializationError("Event JSON is not valid.", record_type="event", raw_error=exc) from exc

    return event_from_dict(parsed)


# ============================================================================
# EVENT BUS
# ============================================================================

E = TypeVar("E", bound=Event)

EventHandler = Callable[[Event], Awaitable[None] | None]
"""A subscriber: a plain function or a coroutine function taking one ``Event``."""

_ErrorHook = Callable[[EventHandler, Event, BaseException], None]

_CONTEXT_FIELDS = frozenset(
    {"run_id", "step_id", "session_id", "trace_id", "span_id", "parent_span_id", "agent", "attributes"}
)
#: Events that end a run: the bus forgets that run's sequence counter afterwards.
_TERMINAL_TYPES = frozenset({"run.completed", "run.failed", "run.cancelled"})


class Subscription:
    """Handle returned by ``EventBus.subscribe``. Call it, or use ``with``, to unsubscribe."""

    __slots__ = ("_active", "_bus_state", "_patterns", "_predicate", "handler", "name")

    def __init__(
        self,
        handler: EventHandler,
        patterns: tuple[str, ...],
        predicate: Callable[[Event], bool] | None,
        name: str,
        state: _BusState,
    ) -> None:
        self.handler = handler
        self.name = name
        self._patterns = patterns
        self._predicate = predicate
        self._bus_state = state
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def wants(self, event: Event) -> bool:
        if event.type in EXPLICIT_ONLY_EVENTS and event.type not in self._patterns:
            return False

        if self._patterns and not any(_pattern_matches(p, event.type) for p in self._patterns):
            return False

        return self._predicate is None or self._predicate(event)

    def unsubscribe(self) -> None:
        """Stop receiving events (safe to call twice)."""
        if self._active:
            self._active = False
            self._bus_state.remove(self)

    __call__ = unsubscribe

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.unsubscribe()


class _BusState:
    """Subscribers and counters shared by a bus and every child made by ``bind``."""

    def __init__(self, on_error: _ErrorHook | None, raise_errors: bool) -> None:
        self.lock = threading.RLock()
        self.subscriptions: list[Subscription] = []
        self.sequences: dict[str, int] = {}
        self.pending: set[asyncio.Future[None]] = set()
        self.on_error = on_error
        self.raise_errors = raise_errors
        self.emitted = 0
        self.handler_errors = 0

    def remove(self, subscription: Subscription) -> None:
        with self.lock:
            if subscription in self.subscriptions:
                self.subscriptions.remove(subscription)

    def snapshot(self) -> list[Subscription]:
        with self.lock:
            return list(self.subscriptions)

    def next_sequence(self, run_id: str | None, terminal: bool) -> int | None:
        if run_id is None:
            return None

        with self.lock:
            number = self.sequences.get(run_id, 0)

            if terminal:
                self.sequences.pop(run_id, None)
            else:
                self.sequences[run_id] = number + 1

            return number

    def report(self, handler: EventHandler, event: Event, error: BaseException) -> None:
        with self.lock:
            self.handler_errors += 1

        if self.raise_errors:
            raise error

        if self.on_error is not None:
            try:
                self.on_error(handler, event, error)
            except Exception:  # a broken error hook must not break emission either
                logger.exception("Event error hook failed")
        else:
            logger.warning(
                "Event handler %r failed on %s: %s", getattr(handler, "__name__", handler), event.type, error, exc_info=error
            )


class EventBus:
    """Delivers lifecycle events to subscribers.

    * **Subscribers never break the run.** A handler that raises is logged (or
      sent to ``on_error``) and counted in ``handler_errors``; the others still
      run. Set ``raise_errors=True`` in tests to see the failure.
    * **Sync and async handlers** both work. ``emit`` runs sync handlers inline
      and schedules async ones (as tasks when a loop is running, otherwise it
      runs them to completion). ``await aemit`` awaits everything. ``await flush()``
      waits for scheduled handlers.
    * **Filtering.** Subscribe to classes, type strings or globs
      (``"llm.*"``), optionally with a predicate.
    * **Context.** ``bus.bind(run_id=..., trace_id=...)`` returns a child that
      shares the same subscribers and stamps those ids onto every event it
      emits, so emitters do not repeat them.
    * **Ordering.** Events with a ``run_id`` get consecutive ``sequence``
      numbers from the bus.

    Example:
        >>> bus = EventBus()
        >>> bus.subscribe(lambda e: print(e.summary()), "llm.*")
        >>> bus.emit(LLMRequestStarted(request_id="req_1", model="gpt-5"))
        >>> with bus.record() as log:
        ...     run(...)
        >>> log.types()
    """

    def __init__(
        self,
        *,
        on_error: _ErrorHook | None = None,
        raise_errors: bool = False,
        _state: _BusState | None = None,
        _context: Mapping[str, Any] | None = None,
    ) -> None:
        self._state = _state or _BusState(on_error, raise_errors)
        self._context: dict[str, Any] = dict(_context or {})

    # --------------------------------------------------------- subscribing
    def subscribe(
        self,
        handler: EventHandler,
        *types: str | type[Event],
        predicate: Callable[[Event], bool] | None = None,
        name: str | None = None,
    ) -> Subscription:
        """Register ``handler`` for events matching ``types`` (all events if none given)."""
        patterns = tuple(_pattern_text(t) for t in types)

        if any(not p for p in patterns):
            raise ValueError("Event type patterns must be non-empty strings or Event classes.")

        subscription = Subscription(
            handler, patterns, predicate, name or str(getattr(handler, "__name__", repr(handler))), self._state
        )

        with self._state.lock:
            self._state.subscriptions.append(subscription)

        return subscription

    def on(self, *types: str | type[Event]) -> Callable[[EventHandler], EventHandler]:
        """Decorator form of ``subscribe``.

        Example:
            >>> @bus.on("tool.failed")
            ... def alert(event): ...
        """

        def decorator(handler: EventHandler) -> EventHandler:
            self.subscribe(handler, *types)

            return handler

        return decorator

    def record(self, *types: str | type[Event]) -> EventLog:
        """An ``EventLog`` already subscribed; use it as a context manager to stop recording."""
        log = EventLog()
        log._subscription = self.subscribe(log, *types, name="event-log")

        return log

    def asks_for(self, event_type: str) -> bool:
        """Whether an active subscriber names ``event_type`` exactly (used to emit opt-in events only when wanted)."""
        return any(event_type in subscription._patterns for subscription in self._state.snapshot())

    @property
    def subscriber_count(self) -> int:
        return len(self._state.snapshot())

    @property
    def emitted_count(self) -> int:
        return self._state.emitted

    @property
    def handler_errors(self) -> int:
        """How many times a subscriber raised."""
        return self._state.handler_errors

    # -------------------------------------------------------------- context
    def bind(self, **context: Any) -> EventBus:
        """Child bus sharing this bus's subscribers, stamping ``context`` onto its events.

        Allowed keys: ``run_id, step_id, session_id, trace_id, span_id,
        parent_span_id, agent, attributes`` (attributes are merged, not replaced).
        Values already set on an event win over the bound context.
        """
        unknown = sorted(set(context) - _CONTEXT_FIELDS)

        if unknown:
            raise TypeError(f"bind() got unknown context field(s): {', '.join(unknown)}.")

        merged = {**self._context, **context}

        if "attributes" in context:
            merged["attributes"] = {**self._context.get("attributes", {}), **context["attributes"]}

        return EventBus(_state=self._state, _context=merged)

    @property
    def context(self) -> dict[str, Any]:
        return dict(self._context)

    def _prepare(self, event: Event) -> Event:
        changes: dict[str, Any] = {}

        for key, value in self._context.items():
            if key == "attributes":
                if value:
                    changes["attributes"] = {**value, **event.attributes}
            elif getattr(event, key) is None:
                changes[key] = value

        run_id = changes.get("run_id", event.run_id)

        if event.sequence is None:
            sequence = self._state.next_sequence(run_id, event.type in _TERMINAL_TYPES)

            if sequence is not None:
                changes["sequence"] = sequence

        return event.evolve(**changes) if changes else event

    # -------------------------------------------------------------- emitting
    def emit(self, event: E) -> E:
        """Deliver ``event`` to matching subscribers and return it (with context applied).

        Never raises because of a subscriber (unless ``raise_errors``).
        """
        prepared = cast("E", self._prepare(event))
        self._state.emitted += 1

        for subscription in self._state.snapshot():
            if not subscription.wants(prepared):
                continue

            try:
                result = subscription.handler(prepared)
            except Exception as exc:
                self._state.report(subscription.handler, prepared, exc)
                continue

            if inspect.isawaitable(result):
                self._schedule(subscription.handler, prepared, result)

        return prepared

    async def aemit(self, event: E) -> E:
        """Like ``emit`` but awaits async handlers (they run concurrently)."""
        prepared = cast("E", self._prepare(event))
        self._state.emitted += 1
        waiting: list[Awaitable[None]] = []

        for subscription in self._state.snapshot():
            if not subscription.wants(prepared):
                continue

            try:
                result = subscription.handler(prepared)
            except Exception as exc:
                self._state.report(subscription.handler, prepared, exc)
                continue

            if inspect.isawaitable(result):
                waiting.append(self._guard(subscription.handler, prepared, result))

        if waiting:
            await asyncio.gather(*waiting)

        return prepared

    async def _guard(self, handler: EventHandler, event: Event, awaitable: Awaitable[None]) -> None:
        try:
            await awaitable
        except Exception as exc:
            self._state.report(handler, event, exc)

    def _schedule(self, handler: EventHandler, event: Event, awaitable: Awaitable[None]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._guard(handler, event, awaitable))

            return

        task = loop.create_task(self._guard(handler, event, awaitable))
        self._state.pending.add(task)
        task.add_done_callback(self._state.pending.discard)

    async def flush(self) -> None:
        """Wait for async handlers scheduled by ``emit``."""
        while self._state.pending:
            await asyncio.gather(*list(self._state.pending), return_exceptions=True)

    def clear(self) -> None:
        """Remove every subscriber (and forget run sequence counters)."""
        with self._state.lock:
            for subscription in self._state.subscriptions:
                subscription._active = False

            self._state.subscriptions.clear()
            self._state.sequences.clear()


class EventLog:
    """An in-memory list of events, usable as a handler. For tests, notebooks and the CLI.

    Example:
        >>> with bus.record("llm.*") as log:
        ...     client.chat("hi")
        >>> log.types()
        ['llm.request.started', 'llm.request.completed']
        >>> log.of_type(LLMRequestCompleted)[0].usage.total_tokens
    """

    def __init__(self) -> None:
        self._events: list[Event] = []
        self._subscription: Subscription | None = None

    def __call__(self, event: Event) -> None:
        self._events.append(event)

    def __iter__(self) -> Iterator[Event]:
        return iter(list(self._events))

    def __len__(self) -> int:
        return len(self._events)

    def __bool__(self) -> bool:
        return bool(self._events)

    def __getitem__(self, index: int) -> Event:
        return self._events[index]

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def stop(self) -> None:
        """Stop recording (the events already captured stay)."""
        if self._subscription is not None:
            self._subscription.unsubscribe()

    def clear(self) -> None:
        self._events.clear()

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    @property
    def last(self) -> Event | None:
        return self._events[-1] if self._events else None

    def types(self) -> list[str]:
        """The ``type`` of each event, in order."""
        return [event.type for event in self._events]

    def of_type(self, cls: type[E]) -> list[E]:
        """Events that are instances of ``cls``, typed as ``cls``."""
        return [event for event in self._events if isinstance(event, cls)]

    def matching(self, *patterns: str | type[Event]) -> list[Event]:
        """Events whose type matches a class, type string or glob."""
        return [event for event in self._events if event.matches(*patterns)]

    def summaries(self) -> list[str]:
        return [event.summary() for event in self._events]
