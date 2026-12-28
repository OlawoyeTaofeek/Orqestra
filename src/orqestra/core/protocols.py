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
Shared state               ``BudgetStore``, ``IdempotencyStore`` (+ ``IdempotencyRecord``),
                           ``SessionStore`` (+ ``SessionRecord``),
                           ``Checkpointer`` (+ ``Checkpoint``)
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
   correctly. Nothing from ``httpx2``, ``openai`` or ``botocore`` may escape.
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

Shared-state stores
-------------------
Budgets, idempotency records, conversations and checkpoints live behind these
protocols so one process can use the in-memory defaults (``orqestra.core.stores``)
and many workers can share SQLite, Redis or Postgres without any other change.
``BudgetStore`` and ``IdempotencyStore`` are **synchronous**: they sit on the hot
path of every model and tool call, including synchronous code, and must answer in
about a millisecond. ``SessionStore`` and ``Checkpointer`` are **asynchronous**:
they move whole conversations and run states.

Every store must make its check-and-write operations **atomic across processes**
(``reserve``, ``claim``, ``take_over``, ``append``): that is the whole point.

This module imports other ``core`` modules only.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field
from typing_extensions import TypeVar, get_protocol_members

from .errors import ConfigurationError
from .events import ApprovalRequested, Event, StreamEvent
from .messages import Message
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
    "BudgetStore",
    "ChatProvider",
    "Checkpoint",
    "Checkpointer",
    "Clock",
    "EmbeddingProvider",
    "EventSink",
    "EventStore",
    "Guardrail",
    "GuardrailResult",
    "GuardrailStage",
    "IdempotencyRecord",
    "IdempotencyStatus",
    "IdempotencyStore",
    "ImageProvider",
    "Provider",
    "ResponseCache",
    "SessionRecord",
    "SessionStore",
    "SpeechProvider",
    "StreamingProvider",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolSource",
    "TranscriptionProvider",
    "VideoProvider",
    "ensure_implements",
    "missing_members",
]


# ============================================================================
# DATA TYPES USED BY THE PROTOCOLS
# ============================================================================

GuardrailStage = Literal["input", "output", "tool_input", "tool_output"]
"""Where in a run a guardrail is applied."""


class GuardrailResult(OrqestraModel):
    """A guardrail's verdict on a piece of text.

    A guardrail is any object with a ``name`` and an async ``check(content, *, stage)`` method that returns one
    of these. Give guardrails to an agent with ``input_guardrails=`` (checked before the model sees the text)
    or ``output_guardrails=`` (checked before the answer is returned or stored).

    Build one with ``GuardrailResult.ok()``, ``.redact(cleaned_text, reason)`` or ``.block(reason)``, or
    ``GuardrailResult(action="warn", reason=...)``.

    Attributes:
        action: ``"allow"`` lets the content through; ``"warn"`` lets it through and records the reason;
            ``"redact"`` replaces it with ``content``; ``"block"`` stops the run with
            ``GuardrailViolationError``.
        reason: Why, for logs, traces and the error message.
        content: The cleaned text, for ``"redact"``.
        details: Anything else worth recording.

    Example:
        ```python
        import re

        import orqestra as oq


        class HideBvn:
            \"\"\"Hides an 11-digit BVN before the text leaves your computer.\"\"\"

            name = "hide_bvn"

            async def check(self, content, *, stage):
                hidden = re.sub(r"\\b\\d{11}\\b", "[BVN]", content)
                if hidden != content:
                    return oq.GuardrailResult.redact(hidden, "BVN hidden")
                return oq.GuardrailResult.ok()


        agent = oq.Agent("openai:gpt-4o-mini", input_guardrails=[HideBvn()])
        agent.run("My BVN is 22123456789. Why was my transfer refused?")   # the model sees "[BVN]"
        ```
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
    """A person's answer to an approval request.

    An approval handler (``approvals=`` on an agent or tool loop) returns one for each tool call that needs
    approval. For a paused durable run, pass them to ``agent.resume(run_id, approvals={...})``, where ``True``
    and ``False`` are shortcuts for approved and rejected.

    Attributes:
        decision: ``"approved"``; ``"rejected"`` (the call does not run, and the model reads ``reason``); or
            ``"modified"``: approved with changed ``arguments``, which are checked against the tool's schema
            again before it runs.
        decided_by: Who decided, for the record.
        reason: Why, shown to the model when the call is rejected.
        arguments: The changed arguments, for ``"modified"``.
        decided_at: When the decision was made.

    Example:
        ```python
        import orqestra as oq


        class Manager:
            \"\"\"Asks a person. Here it lowers large refunds; in real life, ask on Slack, WhatsApp or a web page.\"\"\"

            async def request(self, approval):
                if approval.arguments.get("amount_ngn", 0) > 20000:
                    changed = {**approval.arguments, "amount_ngn": 20000}
                    return oq.ApprovalDecision(decision="modified", arguments=changed, decided_by="Amaka")
                return oq.ApprovalDecision(decision="approved", decided_by="Amaka")
        ```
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


# ============================================================================
# TOOLS
# ============================================================================


DepsT_co = TypeVar("DepsT_co", covariant=True, default=Any)


@runtime_checkable
class ToolContext(Protocol[DepsT_co]):
    """What a running tool may know about its call.

    Add a parameter typed ``ctx: oq.ToolContext`` to a tool and Orqestra fills it in. The model never sees it,
    so it is the place for what the model must not choose: the signed-in customer, a database handle, the
    tenant. ``ToolContext[ShopDeps]`` types ``ctx.deps`` for an agent made with ``deps_type=ShopDeps``.

    Tools that cause side effects (payments, SMS, database writes) should pass ``idempotency_key`` to the
    external system: it is the same on every retry and after a crash-resume, so the effect happens once.

    Attributes:
        run_id: The run this call belongs to.
        call_id: The id of this tool call.
        idempotency_key: The same for every attempt of this call, across retries and resumes.
        attempt: 1 for the first execution, 2 for the first retry, and so on.
        deps: The run's ``deps`` (your application's objects), or ``None``.

    Example:
        ```python
        from dataclasses import dataclass

        import orqestra as oq


        @dataclass
        class Shop:
            customer_id: str


        @oq.tool(side_effects=True)
        def send_receipt(order_id: str, ctx: oq.ToolContext[Shop]) -> str:
            \"\"\"Text the customer a receipt for an order.\"\"\"
            # sms.send(to=ctx.deps.customer_id, ..., idempotency_key=ctx.idempotency_key)
            return f"receipt for {order_id} sent to {ctx.deps.customer_id} (key {ctx.idempotency_key[:8]}...)"
        ```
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

    @property
    def deps(self) -> DepsT_co:
        """The run's ``deps`` (your application's objects), or ``None``."""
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
class ToolSource(Protocol):
    """Something that supplies tools when a run starts: an MCP server, a set of service tools, an agent.

    ``tools=[...]`` on an ``Agent`` accepts tool sources next to plain tools. The source is asked once per run, so it
    may connect lazily and its tools may change between runs (an MCP server that added a tool).
    """

    async def get_tools(self) -> Sequence[Tool]:
        """The tools to offer for this run.

        Raises:
            OrqestraError: The source cannot supply them (an MCP server that cannot be reached).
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
# SHARED STATE
# ============================================================================


@runtime_checkable
class BudgetStore(Protocol):
    """Where a ``Budget`` keeps its counters, so several workers can share one budget.

    Counters are named (``cost_usd``, ``input_tokens``, ``output_tokens``,
    ``total_tokens``, ``llm_calls``, ``tool_calls``, ``unpriced_calls``) and kept
    per budget ``name``. A *hold* reserves an amount before work starts, so work
    running in parallel cannot all spend the same remaining money; ``commit``
    replaces the hold with what was really used. A hold left by a crashed process
    expires after ``ttl_seconds`` and stops counting.
    """

    def reserve(
        self, name: str, amounts: Mapping[str, float], limits: Mapping[str, float], *, ttl_seconds: float
    ) -> str | None:
        """Atomically hold ``amounts`` if, for every counter in ``limits``, used + held + amount <= limit.

        Returns:
            The hold's id, or ``None`` when it does not fit (nothing is held then).
        """
        ...

    def commit(self, name: str, used: Mapping[str, float], *, hold: str | None = None) -> None:
        """Add ``used`` to the counters and drop ``hold`` (if given), in one step."""
        ...

    def totals(self, name: str) -> tuple[dict[str, float], dict[str, float]]:
        """``(used, held)`` for ``name``: what was spent, and what live holds reserve."""
        ...

    def reset(self, name: str) -> None:
        """Forget every counter and hold of ``name`` (a new month, a test)."""
        ...


IdempotencyStatus = Literal["started", "completed"]
"""``started``: the action was claimed and may be running, or may have been cut off. ``completed``: it happened."""


class IdempotencyRecord(OrqestraModel):
    """What an ``IdempotencyStore`` knows about one side-effecting action.

    Attributes:
        key: The action's idempotency key.
        tool_name: The tool that performs it.
        status: ``started`` or ``completed``.
        arguments: The arguments it was called with.
        result: For ``completed``: the tool result given to the model, as JSON.
        run_id: The run that claimed it last.
        token: Changes on every claim and take-over (for compare-and-set).
        started_at: When it was claimed (or taken over).
        finished_at: When it was completed.
    """

    key: str
    tool_name: str
    status: IdempotencyStatus
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    run_id: str | None = None
    token: str
    started_at: datetime
    finished_at: datetime | None = None


@runtime_checkable
class IdempotencyStore(Protocol):
    """Remembers side-effecting actions by key, so a repeat never acts twice.

    The tool executor ``claim``s a key before it runs a side-effecting tool. A
    ``completed`` record means the action happened: its first result is given back
    and the tool does not run. A ``started`` record means another run is doing it,
    or a crash cut it off: the executor never re-runs it blindly.

    People resolve an unknown outcome here too: ``complete(key, result)`` when the
    action did happen, ``release(key)`` when it did not.
    """

    def claim(self, key: str, *, tool_name: str, arguments: Mapping[str, Any], run_id: str | None) -> IdempotencyRecord | None:
        """Atomically record ``key`` as ``started``. ``None`` means the caller now owns it; else the existing record."""
        ...

    def take_over(self, key: str, *, token: str, run_id: str | None) -> IdempotencyRecord | None:
        """Claim a ``started`` record whose ``token`` is still ``token`` (nobody else took it). ``None`` if that changed."""
        ...

    def complete(self, key: str, result: Mapping[str, Any]) -> None:
        """Record that the action happened, with the result to give back for repeats."""
        ...

    def release(self, key: str) -> None:
        """Forget ``key``: the action certainly did not happen and may run again."""
        ...

    def get(self, key: str) -> IdempotencyRecord | None:
        """The record for ``key``, if any."""
        ...


class SessionRecord(OrqestraModel):
    """A conversation as stored: every message, and a version that grows with each write."""

    session_id: str
    messages: list[Message] = Field(default_factory=list)
    version: int = Field(default=0, ge=0)
    updated_at: datetime | None = None


@runtime_checkable
class SessionStore(Protocol):
    """Conversation history by session id, safe when two requests arrive at once.

    ``append`` is a compare-and-set on ``version``: it raises
    ``SessionConflictError`` when the session changed after it was loaded, so two
    simultaneous turns can never interleave or lose a message.
    """

    async def load(self, session_id: str) -> SessionRecord:
        """The session (an empty one at version 0 if it does not exist)."""
        ...

    async def append(self, session_id: str, messages: Sequence[Message], *, expected_version: int) -> SessionRecord:
        """Add ``messages`` if the stored version is still ``expected_version``; returns the new record."""
        ...

    async def clear(self, session_id: str) -> None:
        """Delete the session."""
        ...


class Checkpoint(OrqestraModel):
    """A saved run state, so a run can resume after a crash or a long wait for a person.

    Attributes:
        id: Unique checkpoint id.
        thread_id: The line of work it belongs to (one conversation, one order).
        run_id: The run that saved it.
        step: The step it was saved after.
        state: Everything needed to resume, as JSON.
        parent_id: The checkpoint it continues from (for history and forks).
        created_at: When it was saved.
    """

    id: str
    thread_id: str
    run_id: str | None = None
    step: int = Field(default=0, ge=0)
    state: dict[str, Any] = Field(default_factory=dict)
    parent_id: str | None = None
    created_at: datetime


@runtime_checkable
class Checkpointer(Protocol):
    """Saves and loads checkpoints by thread. Durable runs (pause, resume, replay) are built on it."""

    async def put(self, checkpoint: Checkpoint) -> None:
        """Save ``checkpoint``."""
        ...

    async def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        """That checkpoint, or the thread's latest when ``checkpoint_id`` is ``None``."""
        ...

    async def history(self, thread_id: str, *, limit: int | None = None) -> list[Checkpoint]:
        """The thread's checkpoints, newest first."""
        ...

    async def delete(self, thread_id: str) -> None:
        """Delete every checkpoint of the thread."""
        ...


# ============================================================================
# HELPERS
# ============================================================================


def _protocol_members(protocol: type) -> list[str]:
    # typing_extensions, because ``__protocol_attrs__`` only exists from Python 3.12 (we support 3.11).
    return sorted(get_protocol_members(protocol))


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
