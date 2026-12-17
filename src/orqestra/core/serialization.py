"""Versioned storage format for everything Orqestra persists.

Anything written to SQLite, a JSONL file, a queue or a cloud API goes through
this module, so a record written today can still be read after the SDK changes.

The envelope
------------
Every stored record is wrapped the same way::

    {"record": "chat_response", "schema_version": 1, "data": {...}}

* ``record`` names the kind of record (``message``, ``messages``, ``chat_request``,
  ``chat_response``, ``usage``, ``event``, ``error``, ``run_snapshot``).
* ``schema_version`` is the version of *that record's* layout.
* ``data`` is the JSON-safe payload.

Reading rules
-------------
* A record from a **newer** schema raises ``SchemaVersionError``: the SDK never
  guesses at fields it does not know.
* A record from an **older** schema is migrated forward, one version at a time,
  by the migrations registered for that record. A gap in the chain is an error.
* An unknown ``record`` name, a missing key or invalid data raises
  ``SerializationError``. Bad input never surfaces as a ``KeyError``.

Quick start::

    >>> text = dumps(response)               # JSON text, ready for a database column
    >>> response = loads(text)               # back to a ChatResponse
    >>> response = load_as(data, ChatResponse)   # typed; checks the record kind

Resuming runs
-------------
``RunSnapshot`` is the checkpoint a durable run saves after each step: messages,
usage, pending tool calls, free-form state and status. It is an ordinary record,
so it is versioned and stored like the others.

Adding your own record
----------------------
``register_record(RecordCodec(name=..., version=..., matches=..., encode=..., decode=...))``.
When a layout changes, bump ``version`` and add ``migrations={old_version: fn}``,
where ``fn`` turns the old ``data`` into the next version's ``data``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, overload

from pydantic import Field, field_validator

from orqestra.core.blocks import ToolCall
from orqestra.core.errors import (
    OrqestraError,
    ProviderError,
    SchemaVersionError,
    SerializationError,
)
from orqestra.core.events import ErrorInfo, Event, event_from_dict, event_to_dict
from orqestra.core.ids import new_run_id
from orqestra.core.messages import BaseMessage, Message, coerce_message, message_to_dict
from orqestra.core.models import OrqestraModel
from orqestra.core.types import ChatRequest, ChatResponse
from orqestra.core.usage import Usage

__all__ = [
    "RecordCodec",
    "RunSnapshot",
    "RunStatus",
    "dump",
    "dumps",
    "error_from_info",
    "load",
    "load_as",
    "loads",
    "migrate",
    "read_jsonl",
    "record_versions",
    "redact",
    "register_record",
    "to_jsonl",
    "unregister_record",
    "write_jsonl",
]

T = TypeVar("T")

# ============================================================================
# RUN SNAPSHOT
# ============================================================================

RunStatus = Literal["running", "paused", "awaiting_approval", "completed", "failed", "cancelled"]
"""Where a run is: ``paused`` and ``awaiting_approval`` can be resumed, the last three cannot."""

_TERMINAL: frozenset[str] = frozenset({"completed", "failed", "cancelled"})


def _utcnow() -> datetime:
    return datetime.now(UTC)


class RunSnapshot(OrqestraModel):
    """A checkpoint of a run: enough to continue it in another process.

    Attributes:
        run_id: The run this belongs to.
        agent: Name of the agent or flow, if any.
        status: See ``RunStatus``.
        step: How many steps have completed (the next one to run is ``step``).
        messages: The conversation so far.
        usage: Tokens and cost spent so far, so a resumed run keeps its budget honest.
        pending_tool_calls: Calls the model asked for that have not been executed
            (for example waiting for approval).
        state: Free-form JSON-safe data the agent or flow wants back on resume.
        error: Why the run failed, when it did.
    """

    run_id: str = Field(default_factory=new_run_id)
    agent: str | None = None
    session_id: str | None = None
    status: RunStatus = "running"
    step: int = Field(default=0, ge=0)
    messages: tuple[Message, ...] = ()
    usage: Usage = Field(default_factory=Usage)
    pending_tool_calls: tuple[ToolCall, ...] = ()
    state: dict[str, Any] = Field(default_factory=dict)
    error: ErrorInfo | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    @field_validator("state")
    @classmethod
    def _state_is_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"state must be JSON-serialisable: {exc}") from exc

        return value

    @property
    def is_terminal(self) -> bool:
        """True once the run has completed, failed or been cancelled."""
        return self.status in _TERMINAL

    @property
    def resumable(self) -> bool:
        """True when ``status`` allows continuing the run."""
        return self.status not in _TERMINAL

    def advance(self, **changes: Any) -> RunSnapshot:
        """A copy with ``changes`` applied and ``updated_at`` refreshed."""
        return self.evolve(updated_at=_utcnow(), **changes)


# ============================================================================
# CODECS AND REGISTRY
# ============================================================================


@dataclass(frozen=True, slots=True)
class RecordCodec:
    """How one kind of record is written and read.

    Attributes:
        name: The ``record`` name in the envelope.
        version: The current ``schema_version`` this install writes.
        matches: Whether an object belongs to this codec (used by ``dump``).
        encode: Object to JSON-safe ``data``.
        decode: ``data`` (already migrated to ``version``) back to the object.
        migrations: ``{v: fn}`` where ``fn`` turns version ``v`` data into version
            ``v + 1`` data. It must cover every version from 1 to ``version - 1``.
    """

    name: str
    version: int
    matches: Callable[[Any], bool]
    encode: Callable[[Any], Any]
    decode: Callable[[Any], Any]
    migrations: Mapping[int, Callable[[Any], Any]] = field(default_factory=dict)


_LOCK = threading.RLock()
_CODECS: dict[str, RecordCodec] = {}


def register_record(codec: RecordCodec, *, replace: bool = False) -> None:
    """Teach ``dump`` and ``load`` a new kind of record.

    Raises:
        ValueError: The name is taken (and ``replace`` is false), the version is
            below 1, or the migrations leave a gap.
    """
    if not codec.name.strip():
        raise ValueError("A record needs a name.")

    if codec.version < 1:
        raise ValueError("A record's version starts at 1.")

    missing = [v for v in range(1, codec.version) if v not in codec.migrations]

    if missing:
        raise ValueError(
            f"Record {codec.name!r} is at version {codec.version} but has no migration from version(s) "
            f"{', '.join(map(str, missing))}."
        )

    with _LOCK:
        if codec.name in _CODECS and not replace:
            raise ValueError(f"A record named {codec.name!r} is already registered.")

        _CODECS[codec.name] = codec


def unregister_record(name: str) -> None:
    """Forget a record kind (mostly for tests). Unknown names are ignored."""
    with _LOCK:
        _CODECS.pop(name, None)


def record_versions() -> dict[str, int]:
    """The current schema version of every registered record kind."""
    with _LOCK:
        return {name: codec.version for name, codec in _CODECS.items()}


def _codec_for(name: str) -> RecordCodec:
    with _LOCK:
        codec = _CODECS.get(name)

        if codec is None:
            known = ", ".join(sorted(_CODECS)) or "none"

            raise SerializationError(f"Unknown record kind {name!r}. Known kinds: {known}.", record_type=name)

        return codec


# ============================================================================
# DUMP / LOAD
# ============================================================================


def dump(obj: Any) -> dict[str, Any]:
    """Wrap ``obj`` in a versioned envelope (a JSON-safe dict).

    Raises:
        SerializationError: No codec handles this kind of object, or encoding failed.
    """
    with _LOCK:
        codecs = list(_CODECS.values())

    for codec in codecs:
        if codec.matches(obj):
            try:
                data = codec.encode(obj)
            except OrqestraError:
                raise
            except Exception as exc:
                raise SerializationError(
                    f"Could not encode a {type(obj).__name__} as {codec.name!r}: {exc}",
                    record_type=codec.name,
                    raw_error=exc,
                ) from exc

            return {"record": codec.name, "schema_version": codec.version, "data": data}

    raise SerializationError(
        f"Cannot store a {type(obj).__name__}. Known kinds: {', '.join(sorted(record_versions()))}.",
        record_type=type(obj).__name__,
    )


def migrate(name: str, data: Any, from_version: int) -> Any:
    """Bring ``data`` of record kind ``name`` from ``from_version`` up to the current version.

    Raises:
        SchemaVersionError: ``from_version`` is newer than this install knows.
        SerializationError: The kind is unknown, or a migration is missing or fails.
    """
    codec = _codec_for(name)

    if from_version > codec.version:
        raise SchemaVersionError(record_type=name, found=from_version, supported=codec.version)

    if from_version < 1:
        raise SerializationError(f"Invalid schema_version {from_version} for {name!r}.", record_type=name)

    for version in range(from_version, codec.version):
        step = codec.migrations.get(version)

        if step is None:
            raise SerializationError(
                f"No migration from version {version} of {name!r}: the record cannot be read.", record_type=name
            )

        try:
            data = step(data)
        except OrqestraError:
            raise
        except Exception as exc:
            raise SerializationError(
                f"Migrating {name!r} from version {version} failed: {exc}", record_type=name, raw_error=exc
            ) from exc

    return data


def load(envelope: Mapping[str, Any]) -> Any:
    """Rebuild an object from ``dump`` output, migrating older versions.

    Raises:
        SchemaVersionError: The record is from a newer schema.
        SerializationError: The envelope is malformed, the kind is unknown, or the data is invalid.
    """
    if not isinstance(envelope, Mapping):
        raise SerializationError(f"A record must be a mapping, got {type(envelope).__name__}.")

    name = envelope.get("record")
    version = envelope.get("schema_version")

    if not isinstance(name, str) or not name:
        raise SerializationError("A record needs a string 'record' name.")

    if isinstance(version, bool) or not isinstance(version, int):
        raise SerializationError("A record needs an integer 'schema_version'.", record_type=name)

    if "data" not in envelope:
        raise SerializationError("A record needs a 'data' field.", record_type=name)

    data = migrate(name, envelope["data"], version)
    codec = _codec_for(name)

    try:
        return codec.decode(data)
    except OrqestraError as exc:
        if isinstance(exc, SerializationError):
            raise

        raise SerializationError(f"Invalid {name!r} record: {exc}", record_type=name, raw_error=exc) from exc
    except Exception as exc:
        raise SerializationError(f"Invalid {name!r} record: {exc}", record_type=name, raw_error=exc) from exc


@overload
def load_as(envelope: Mapping[str, Any], expected: type[T]) -> T: ...


@overload
def load_as(envelope: Mapping[str, Any], expected: tuple[type[T], ...]) -> T: ...


def load_as(envelope: Mapping[str, Any], expected: Any) -> Any:
    """``load``, then check the result is an ``expected`` type (a class or tuple of classes).

    Raises:
        SerializationError: The record loaded as something else.
    """
    result = load(envelope)

    if not isinstance(result, expected):
        wanted = expected.__name__ if isinstance(expected, type) else "/".join(t.__name__ for t in expected)

        raise SerializationError(
            f"Expected a {wanted} but the record holds a {type(result).__name__}.",
            record_type=str(envelope.get("record", "")),
        )

    return result


def dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = False) -> str:
    """``dump`` to JSON text (compact unless ``indent`` is given; UTF-8 kept readable)."""
    envelope = dump(obj)

    try:
        return json.dumps(
            envelope,
            ensure_ascii=False,
            indent=indent,
            sort_keys=sort_keys,
            separators=None if indent else (",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise SerializationError(
            f"A {type(obj).__name__} is not JSON-serialisable: {exc}", record_type=envelope["record"], raw_error=exc
        ) from exc


def loads(text: str | bytes | bytearray) -> Any:
    """``load`` from JSON text.

    Raises:
        SerializationError: The text is not JSON, or the record is invalid.
    """
    try:
        envelope = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise SerializationError(f"Record JSON is not valid: {exc}", raw_error=exc) from exc

    return load(envelope)


# ============================================================================
# ERRORS
# ============================================================================


def _error_classes() -> dict[str, type[OrqestraError]]:
    found: dict[str, type[OrqestraError]] = {}
    stack: list[type[OrqestraError]] = [OrqestraError]

    while stack:
        current = stack.pop()

        for sub in current.__subclasses__():
            found.setdefault(sub.code, sub)
            stack.append(sub)

    return found


def error_from_info(info: ErrorInfo) -> OrqestraError:
    """Rebuild a typed exception from a stored ``ErrorInfo``.

    Looks up the Orqestra error class by its stable ``code``, so a resumed run can
    re-raise (or a retry policy can inspect) a real ``RateLimitError`` instead of a
    dictionary. Unknown codes, and non-Orqestra exceptions, come back as a plain
    ``OrqestraError`` carrying the message. The original traceback and
    ``raw_error`` are never stored, so they are not restored.
    """
    cls = _error_classes().get(info.code, OrqestraError)

    try:
        error = cls(info.message)
    except (TypeError, ValueError):  # a subclass with required arguments: fall back to the base
        error = OrqestraError(info.message)

    error.retryable = info.retryable
    error.fallback_eligible = info.fallback_eligible

    if isinstance(error, ProviderError):
        error.status_code = info.status_code

        if info.provider:
            error.provider = info.provider

        if info.model:
            error.model = info.model

    return error


# ============================================================================
# REDACTION
# ============================================================================


def redact(
    value: Any,
    *,
    keys: Iterable[str] = ("authorization", "api_key", "apikey", "x-api-key", "password", "secret", "token"),
    mask: str = "[REDACTED]",
    max_chars: int | None = None,
) -> Any:
    """A copy of a JSON-like value that is safe to store when content capture is off.

    * Values under any of ``keys`` (compared case-insensitively) become ``mask``.
    * With ``max_chars``, longer strings are cut and marked ``...[+N chars]``, which
      also shrinks base64 images and large tool outputs to a size that fits in a trace.

    Mappings, lists and tuples are rebuilt (never changed in place), and everything
    else is returned as it is. Use it on ``dump`` output before writing a trace::

        safe = redact(dump(event), keys=settings.telemetry.redact_keys, max_chars=500)
    """
    names = frozenset(key.lower() for key in keys)

    def walk(node: Any) -> Any:
        if isinstance(node, Mapping):
            return {
                key: (mask if isinstance(key, str) and key.lower() in names else walk(item))
                for key, item in node.items()
            }

        if isinstance(node, (list, tuple)):
            return [walk(item) for item in node]

        if isinstance(node, str) and max_chars is not None and len(node) > max_chars:
            return f"{node[:max_chars]}...[+{len(node) - max_chars} chars]"

        return node

    return walk(value)


# ============================================================================
# JSON LINES
# ============================================================================


def to_jsonl(objects: Iterable[Any]) -> Iterator[str]:
    """One JSON line per object (no trailing newline), each a ``dumps`` record."""
    for obj in objects:
        yield dumps(obj)


def write_jsonl(path: str | Path, objects: Iterable[Any], *, append: bool = True) -> int:
    """Write objects as JSON lines. Returns how many were written.

    Appending is the default, which suits a growing event log. Lines are flushed
    together at the end, so a failure part-way leaves only whole lines behind.
    """
    lines = [line + "\n" for line in to_jsonl(objects)]
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("a" if append else "w", encoding="utf-8") as handle:
        handle.write("".join(lines))

    return len(lines)


def read_jsonl(path: str | Path, *, skip_invalid: bool = False) -> Iterator[Any]:
    """Read objects back from ``write_jsonl`` output, one at a time (the file is streamed).

    Args:
        skip_invalid: Skip lines that fail to load (a torn last line after a crash,
            say) instead of raising. A record from a *newer* schema always raises,
            because skipping it would silently lose data.

    Raises:
        SerializationError: A line is invalid (with its line number), unless skipped.
        SchemaVersionError: A line is from a newer schema.
    """
    source = Path(path).expanduser()

    with source.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            try:
                yield loads(text)
            except SchemaVersionError:
                raise
            except SerializationError as exc:
                if skip_invalid:
                    continue

                raise SerializationError(
                    f"{source}: line {number}: {exc.message}", record_type=exc.record_type, raw_error=exc
                ) from exc


# ============================================================================
# BUILT-IN RECORDS
# ============================================================================


def _is_message_list(obj: Any) -> bool:
    return isinstance(obj, (list, tuple)) and all(isinstance(item, BaseMessage) for item in obj)


def _register_builtins() -> None:
    builtins = [
        RecordCodec(
            "message",
            1,
            lambda o: isinstance(o, BaseMessage),
            lambda o: message_to_dict(cast("Message", o)),
            lambda d: coerce_message(d),
        ),
        RecordCodec(
            "messages",
            1,
            _is_message_list,
            lambda o: [message_to_dict(m) for m in cast("Sequence[Message]", o)],
            lambda d: [coerce_message(m) for m in _require_list(d, "messages")],
        ),
        RecordCodec(
            "chat_request",
            1,
            lambda o: isinstance(o, ChatRequest),
            lambda o: o.to_dict(mode="json"),
            lambda d: ChatRequest.from_dict(d),
        ),
        RecordCodec(
            "chat_response",
            1,
            lambda o: isinstance(o, ChatResponse),
            lambda o: o.to_dict(mode="json"),
            lambda d: ChatResponse.from_dict(d),
        ),
        RecordCodec(
            "usage",
            1,
            lambda o: isinstance(o, Usage),
            lambda o: o.to_dict(mode="json"),
            lambda d: Usage.from_dict(d),
        ),
        RecordCodec(
            "event",
            1,
            lambda o: isinstance(o, Event),
            lambda o: event_to_dict(o),
            lambda d: event_from_dict(d),
        ),
        RecordCodec(
            "error",
            1,
            lambda o: isinstance(o, (BaseException, ErrorInfo)),
            lambda o: (o if isinstance(o, ErrorInfo) else ErrorInfo.from_exception(o)).to_dict(mode="json"),
            lambda d: ErrorInfo.from_dict(d),
        ),
        RecordCodec(
            "run_snapshot",
            1,
            lambda o: isinstance(o, RunSnapshot),
            lambda o: o.to_dict(mode="json"),
            lambda d: RunSnapshot.from_dict(d),
        ),
    ]

    for codec in builtins:
        register_record(codec, replace=True)


def _require_list(data: Any, record: str) -> list[Any]:
    if not isinstance(data, list):
        raise SerializationError(f"A {record!r} record's data must be a list.", record_type=record)

    return data


_register_builtins()