"""Protocols for the Orqestra SDK: the contracts between layers.

A protocol says *what a component must be able to do* without saying what it is.
The router depends on ``Provider``, not on ``OpenAIProvider``; the agent loop on
``Tool``, not on ``@oq.tool``; the tracer on ``EventSink``, not on SQLite. That is
what lets users plug in their own provider, vector store, guardrail or storage,
and lets tests swap in fakes, without any inheritance from Orqestra classes
(structural typing: if it has the right methods, it fits).

Contents
--------
=========================  =========================================================
Model calls                ``ChatProvider``, ``StreamingProvider``, ``Provider``,
                           ``EmbeddingProvider``, ``Reranker``
Tools                      ``Tool``, ``ToolContext``, ``ToolRegistry``
Retrieval                  ``VectorStore`` (+ ``VectorRecord``, ``VectorMatch``)
Observability & storage    ``EventSink``, ``EventStore``
Safety & control           ``Guardrail`` (+ ``GuardrailResult``),
                           ``ApprovalHandler`` (+ ``ApprovalDecision``)
Infrastructure             ``ResponseCache``, ``Clock``, ``AsyncCloseable``
Helpers                    ``missing_members``, ``ensure_implements``
=========================  =========================================================

The provider contract (read this before writing an adapter)
-----------------------------------------------------------
1. **Async only.** Providers are async; the synchronous ``oq.chat(...)`` API is a
   bridge in the client layer (it also works inside Jupyter). Adapters never
   block the event loop.
2. **Neutral in, neutral out.** ``chat`` takes a ``ChatRequest`` and returns a
   ``ChatResponse``; the adapter owns all translation to and from the wire
   format (tool-call shapes, system-prompt placement, role names, id rules).
3. **Raise Orqestra errors only.** Map every SDK or HTTP failure to the
   ``ProviderError`` family with ``retryable`` / ``fallback_eligible`` set
   correctly. Nothing from ``httpx``, ``openai`` or ``botocore`` may escape.
4. **Do not retry or fall back inside an adapter.** Retries, fallbacks and routing
   are separate layers that need to see each failure to count, back off and trace.
5. **Normalise.** Finish reasons through ``normalize_finish_reason``, usage through
   ``Usage.from_provider``, tool arguments through ``ToolCall.from_arguments``.
6. **Streams start with ``StreamStart`` and end with ``StreamEnd``.** A failure
   *before* the first event is raised; a failure *after* it is raised as
   ``StreamInterruptedError`` carrying ``partial_text``. Never yield after ``StreamEnd``.
7. **Never mutate the request.** It is frozen, and a fallback reuses it.
8. **Report capabilities honestly.** ``capabilities(model)`` drives local
   rejection of impossible requests and the router's choice of fallback; an
   unknown model should return ``ModelCapabilities.unverified()``.

This module imports other ``core`` modules only.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from .errors import ConfigurationError
from .events import ApprovalRequested, Event, StreamEvent
from .media import (
    ImageRequest,
    ImageResponse,
    SpeechRequest,
    SpeechResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    VideoRequest,
    VideoResponse,
)
from .models import OrqestraModel
from .types import (
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelCapabilities,
    ToolSpec,
)

__all__ = [
    "ApprovalDecision",
    "ApprovalHandler",
    "AsyncCloseable",
    "ChatProvider",
    "Clock",
    "EmbeddingProvider",
    "EventSink",
    "EventStore",
    "Guardrail",
    "GuardrailResult",
    "GuardrailStage",
    "ImageProvider",
    "Provider",
    "RerankResult",
    "Reranker",
    "ResponseCache",
    "SpeechProvider",
    "StreamingProvider",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "TranscriptionProvider",
    "VectorMatch",
    "VectorRecord",
    "VectorStore",
    "VideoProvider",
    "ensure_implements",
    "missing_members",
]


# ============================================================================
# DATA TYPES USED BY THE PROTOCOLS
# ============================================================================

GuardrailStage = Literal["input", "output", "tool_input", "tool_output"]
"""Where in a run a guardrail is applied."""


class VectorRecord(OrqestraModel):
    """One item stored in a vector store."""

    id: str
    vector: tuple[float, ...]
    text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorMatch(OrqestraModel):
    """One search hit. Higher ``score`` is more similar (stores normalise to this)."""

    id: str
    score: float
    text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RerankResult(OrqestraModel):
    """One reranked document: its position in the input list and its relevance score."""

    index: int = Field(ge=0)
    score: float


class GuardrailResult(OrqestraModel):
    """A guardrail's verdict.

    ``allow`` lets the content through; ``warn`` lets it through but records it;
    ``redact`` replaces it with ``content`` (the cleaned text); ``block`` stops
    the run with ``reason``.
    """

    action: Literal["allow", "warn", "redact", "block"] = "allow"
    reason: str | None = None
    content: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        """True unless the content was blocked."""
        return self.action != "block"

    @classmethod
    def ok(cls) -> GuardrailResult:
        return cls(action="allow")

    @classmethod
    def block(cls, reason: str, **details: Any) -> GuardrailResult:
        return cls(action="block", reason=reason, details=details)

    @classmethod
    def redact(cls, content: str, reason: str | None = None) -> GuardrailResult:
        return cls(action="redact", content=content, reason=reason)


class ApprovalDecision(OrqestraModel):
    """A human's answer to an approval request.

    ``modified`` approves with changed arguments (``arguments``): the tool runs
    with those instead of what the model proposed.
    """

    decision: Literal["approved", "rejected", "modified"]
    decided_by: str | None = None
    reason: str | None = None
    arguments: dict[str, Any] | None = None
    decided_at: datetime | None = None

    @property
    def approved(self) -> bool:
        return self.decision != "rejected"


# ============================================================================
# SHARED
# ============================================================================


@runtime_checkable
class AsyncCloseable(Protocol):
    """Holds resources (HTTP clients, connections) released with ``aclose``."""

    async def aclose(self) -> None: ...


@runtime_checkable
class Clock(Protocol):
    """Time source. Retry backoff, rate limiting and timeouts use it so tests can
    run instantly with a fake clock instead of sleeping."""

    def now(self) -> datetime:
        """Current time, timezone-aware (UTC)."""
        ...

    def monotonic(self) -> float:
        """Seconds from an arbitrary start; never goes backwards. For durations."""
        ...

    async def sleep(self, seconds: float) -> None: ...


# ============================================================================
# MODEL CALLS
# ============================================================================


@runtime_checkable
class ChatProvider(Protocol):
    """Can answer a chat request."""

    @property
    def name(self) -> str:
        """Stable adapter name: ``"openai"``, ``"anthropic"``, ``"ollama"`` ..."""
        ...

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Send one request and return the complete response.

        Raises:
            ProviderError: Any failure, with ``retryable`` / ``fallback_eligible`` set.
        """
        ...


@runtime_checkable
class StreamingProvider(Protocol):
    """Can stream a chat response as neutral ``StreamEvent`` objects."""

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Yield ``StreamStart``, deltas, ``UsageEvent`` and finally ``StreamEnd``.

        Implement as an ``async def`` generator. A failure before the first event
        is raised; a failure after it is raised as ``StreamInterruptedError``.
        """
        ...


@runtime_checkable
class Provider(ChatProvider, StreamingProvider, AsyncCloseable, Protocol):
    """A complete LLM provider adapter: chat, streaming, capabilities and cleanup."""

    def capabilities(self, model: str) -> ModelCapabilities:
        """What ``model`` can do. Unknown models return ``ModelCapabilities.unverified()``."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Can turn text into vectors. Separate from ``Provider`` because several
    providers (Anthropic) have no embeddings API."""

    @property
    def name(self) -> str: ...

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Embed ``request.input``; vectors come back in input order."""
        ...


@runtime_checkable
class ImageProvider(Protocol):
    """Can generate an image from a prompt."""

    @property
    def name(self) -> str: ...

    async def generate_image(self, request: ImageRequest) -> ImageResponse:
        """Image bytes with their media type."""
        ...


@runtime_checkable
class VideoProvider(Protocol):
    """Can generate a video from a prompt."""

    @property
    def name(self) -> str: ...

    async def generate_video(self, request: VideoRequest) -> VideoResponse:
        """Video bytes with their media type."""
        ...


@runtime_checkable
class SpeechProvider(Protocol):
    """Can turn text into spoken audio."""

    @property
    def name(self) -> str: ...

    async def speak(self, request: SpeechRequest) -> SpeechResponse:
        """Audio bytes with their media type."""
        ...


@runtime_checkable
class TranscriptionProvider(Protocol):
    """Can turn audio into text."""

    @property
    def name(self) -> str: ...

    async def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
        """The transcript."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Reorders documents by relevance to a query (Cohere, Voyage, a local cross-encoder)."""

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """Results sorted best first, each pointing at its input position."""
        ...


# ============================================================================
# TOOLS
# ============================================================================


@runtime_checkable
class ToolContext(Protocol):
    """What a running tool may know about its call. The runtime supplies it.

    Tools that cause side effects (payments, SMS, database writes) should pass
    ``idempotency_key`` to the external system: it is the same on every retry
    and after a crash-resume, so the effect happens once.
    """

    @property
    def run_id(self) -> str | None: ...

    @property
    def call_id(self) -> str: ...

    @property
    def idempotency_key(self) -> str: ...

    @property
    def attempt(self) -> int:
        """1 for the first execution, 2 for the first retry, ..."""
        ...

    def emit(self, event: Event) -> None:
        """Publish a custom lifecycle event from inside the tool."""
        ...


@runtime_checkable
class Tool(Protocol):
    """Something the model can call. ``@oq.tool`` produces these; so can MCP and hand-written classes."""

    @property
    def spec(self) -> ToolSpec:
        """Name, description and JSON schema sent to the model."""
        ...

    async def invoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
        """Run the tool with validated arguments and return a JSON-friendly result.

        Raises:
            ToolError: The tool failed (use the ``ToolError`` subclasses so the
                runtime knows whether to retry and what to tell the model).
        """
        ...


@runtime_checkable
class ToolRegistry(Protocol):
    """A named collection of tools."""

    def get(self, name: str) -> Tool | None: ...

    def names(self) -> list[str]: ...

    def specs(self) -> list[ToolSpec]: ...

    def __contains__(self, name: object) -> bool: ...

    def __len__(self) -> int: ...


# ============================================================================
# RETRIEVAL
# ============================================================================


@runtime_checkable
class VectorStore(Protocol):
    """Stores vectors and finds the nearest ones. Implemented by the in-memory,
    SQLite, pgvector, Qdrant ... backends.

    Implementations raise ``VectorStoreError`` subclasses
    (``CollectionNotFoundError``, ``DimensionMismatchError`` ...).
    """

    async def ensure_collection(self, collection: str, *, dimensions: int) -> None:
        """Create the collection if missing; raise ``DimensionMismatchError`` if it exists with another size."""
        ...

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> int:
        """Insert or replace records by id. Returns how many were written."""
        ...

    async def query(
        self,
        collection: str,
        vector: Sequence[float],
        *,
        top_k: int = 5,
        filter: Mapping[str, Any] | None = None,
    ) -> list[VectorMatch]:
        """Nearest records, most similar first, optionally filtered on metadata equality."""
        ...

    async def delete(self, collection: str, ids: Sequence[str]) -> int:
        """Delete by id. Returns how many existed."""
        ...


# ============================================================================
# OBSERVABILITY & STORAGE
# ============================================================================


@runtime_checkable
class EventSink(Protocol):
    """Receives lifecycle events: the console, SQLite, an OTLP exporter, Orqestra Cloud.

    Sinks are called in batches off the hot path. A sink that fails raises
    ``ExporterError`` (retryable); the exporter queue retries it and the run is
    never affected.
    """

    async def write(self, events: Sequence[Event]) -> None: ...

    async def flush(self) -> None: ...

    async def close(self) -> None: ...


@runtime_checkable
class EventStore(Protocol):
    """Durable, append-only event log: the run journal that makes resume, replay
    and audit possible. Events for one run are returned in ``sequence`` order."""

    async def append(self, event: Event) -> None:
        """Persist one event. Must be durable before returning (write-ahead)."""
        ...

    async def read(self, run_id: str, *, after_sequence: int | None = None) -> list[Event]:
        """Events of a run in order, optionally only those after a sequence number."""
        ...

    async def run_ids(self, *, limit: int = 100) -> list[str]:
        """Most recent run ids first."""
        ...


# ============================================================================
# SAFETY & CONTROL
# ============================================================================


@runtime_checkable
class Guardrail(Protocol):
    """Inspects content at a stage of a run and returns a verdict.

    The runtime emits ``GuardrailTriggered`` for any verdict other than ``allow``.
    """

    @property
    def name(self) -> str: ...

    async def check(self, content: str, *, stage: GuardrailStage) -> GuardrailResult: ...


@runtime_checkable
class ApprovalHandler(Protocol):
    """Gets a human decision for a risky tool call (CLI prompt, Slack, a web inbox).

    May return only after a long time; durable runs pause and persist the request
    instead of holding the process open. Raise ``ApprovalExpiredError`` on timeout.
    """

    async def request(self, approval: ApprovalRequested) -> ApprovalDecision: ...


# ============================================================================
# CACHING
# ============================================================================


@runtime_checkable
class ResponseCache(Protocol):
    """Stores complete responses by key (exact-match now, semantic later)."""

    async def get(self, key: str) -> ChatResponse | None: ...

    async def set(self, key: str, response: ChatResponse, *, ttl_seconds: float | None = None) -> None: ...

    async def delete(self, key: str) -> None: ...


# ============================================================================
# HELPERS
# ============================================================================


def _protocol_members(protocol: type) -> list[str]:
    names: set[str] = set()

    for base in protocol.__mro__:
        if base is Protocol or base is object or base.__name__ == "Generic":
            continue

        names.update(getattr(base, "__protocol_attrs__", ()))

    return sorted(names)


def missing_members(obj: object, protocol: type) -> list[str]:
    """Names the protocol requires that ``obj`` does not have (empty means it fits).

    Checks presence (and that methods are callable), not signatures - type
    checkers verify signatures. Useful for clear errors when a user registers
    their own component.
    """
    missing: list[str] = []

    for name in _protocol_members(protocol):
        if not hasattr(obj, name):
            missing.append(name)

    return missing


def ensure_implements(obj: object, protocol: type, *, label: str = "") -> None:
    """Raise ``ConfigurationError`` listing what ``obj`` lacks for ``protocol``.

    Raises:
        ConfigurationError: ``obj`` does not provide every member of the protocol.
    """
    missing = missing_members(obj, protocol)

    if missing:
        name = label or type(obj).__name__

        raise ConfigurationError(
            f"{name} does not implement {protocol.__name__}: missing {', '.join(missing)}."
        )
