"""Identifier generation for the Orqestra SDK.

Every run, step, tool call, message, approval and trace needs an id, and several
of them need more than uniqueness. This module is the single place ids are made,
so the rules are consistent across the SDK, the SQLite store and the cloud.

Kinds of id
-----------
**Prefixed, time-sortable ids** (``run_01j9z3k8...``). A prefix says what the id
names, so a stray id in a log or a URL is self-explanatory; the rest is a
26-character, lowercase, ULID-style value: a 48-bit millisecond timestamp
followed by 80 random bits, encoded in Crockford base32. Because the timestamp
leads, ids sort by creation time as plain strings, which makes
``ORDER BY id`` and ``orqestra runs list`` cheap and index-friendly. Ids made in
the same millisecond are still strictly increasing within a process.

**OpenTelemetry ids.** ``new_trace_id()`` (32 hex chars) and ``new_span_id()``
(16 hex chars) follow the W3C Trace Context format so spans export to any OTel
backend unchanged. They are random and never all-zero.

**Idempotency keys.** ``idempotency_key(...)`` is *deterministic*: the same run,
step, tool and arguments always give the same key, so a retried or resumed tool
call presents the same key to the outside world (Paystack, a bank, an SMS
gateway) and is not executed twice. Random ids would defeat the purpose.

Provider note
-------------
Prefixed ids are 31-32 characters of ``[a-z0-9_]``, which every major provider
accepts as a tool-call id. A few providers have stricter rules (Mistral wants
exactly nine alphanumeric characters); the provider *adapter* rewrites ids for
the wire and maps them back, so the rest of the SDK never sees that.

This module imports only the standard library.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Mapping
from typing import Any

__all__ = [
    "ID_PREFIXES",
    "canonical_json",
    "id_prefix",
    "id_timestamp_ms",
    "idempotency_key",
    "is_valid_id",
    "new_approval_id",
    "new_call_id",
    "new_event_id",
    "new_flow_id",
    "new_id",
    "new_message_id",
    "new_request_id",
    "new_run_id",
    "new_session_id",
    "new_span_id",
    "new_step_id",
    "new_trace_id",
    "stable_hash",
]

#: Well-known prefixes. ``new_id`` accepts any valid prefix; these are the ones
#: the SDK itself uses.
ID_PREFIXES: dict[str, str] = {
    "run": "an agent or flow run",
    "step": "one step inside a run",
    "call": "a tool call",
    "msg": "a message",
    "req": "an LLM request",
    "appr": "an approval request",
    "sess": "a conversation session",
    "flow": "a flow definition or instance",
    "evt": "a lifecycle event",
}

# Crockford base32, lowercase. Digits sort before letters in ASCII, so the
# encoded strings sort in the same order as the numbers they encode.
_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
_DECODE = {char: index for index, char in enumerate(_ALPHABET)}
_ULID_LENGTH = 26
_PREFIX_RE = re.compile(r"^[a-z][a-z0-9]{0,15}$")
_ID_RE = re.compile(r"^(?P<prefix>[a-z][a-z0-9]{0,15})_(?P<body>[0-9a-hjkmnp-tv-z]{26})$")

_lock = threading.Lock()
_last_ms = -1
_last_random = 0
_RANDOM_BITS = 80
_RANDOM_MAX = (1 << _RANDOM_BITS) - 1


def _now_ms() -> int:
    """Wall-clock milliseconds. A separate function so tests can replace it."""
    return time.time_ns() // 1_000_000


def _encode(value: int, length: int) -> str:
    chars = []

    for _ in range(length):
        chars.append(_ALPHABET[value & 31])
        value >>= 5

    return "".join(reversed(chars))


def _ulid() -> str:
    """Return a 26-char, lowercase, time-sortable id body.

    Strictly increasing within one process even inside a single millisecond (the
    random part is incremented) and when the system clock steps backwards (the
    previous timestamp is kept), so ids never sort out of creation order.
    """
    global _last_ms, _last_random

    with _lock:
        now = _now_ms()

        if now > _last_ms:
            _last_ms = now
            _last_random = int.from_bytes(os.urandom(10), "big")
        else:
            _last_random += 1

            if _last_random > _RANDOM_MAX:  # astronomically unlikely overflow
                _last_ms += 1
                _last_random = int.from_bytes(os.urandom(10), "big")

        timestamp, random_part = _last_ms, _last_random

    return _encode(timestamp, 10) + _encode(random_part, 16)


def new_id(prefix: str) -> str:
    """Create a prefixed, time-sortable id such as ``run_01j9z3k8m2...``.

    Args:
        prefix: 1-16 lowercase letters or digits, starting with a letter.

    Raises:
        ValueError: The prefix is not valid.
    """
    if not isinstance(prefix, str) or not _PREFIX_RE.match(prefix):
        raise ValueError(
            f"Invalid id prefix {prefix!r}: use 1-16 lowercase letters/digits starting with a letter."
        )

    return f"{prefix}_{_ulid()}"


def new_run_id() -> str:
    """Id for an agent or flow run (``run_...``)."""
    return new_id("run")


def new_step_id() -> str:
    """Id for one step of a run (``step_...``)."""
    return new_id("step")


def new_call_id() -> str:
    """Id for a tool call (``call_...``), used when a provider omits one."""
    return new_id("call")


def new_message_id() -> str:
    """Id for a message (``msg_...``)."""
    return new_id("msg")


def new_request_id() -> str:
    """Id for one LLM request made by the SDK (``req_...``)."""
    return new_id("req")


def new_approval_id() -> str:
    """Id for an approval request (``appr_...``)."""
    return new_id("appr")


def new_session_id() -> str:
    """Id for a conversation session (``sess_...``)."""
    return new_id("sess")


def new_flow_id() -> str:
    """Id for a flow (``flow_...``)."""
    return new_id("flow")


def new_event_id() -> str:
    """Id for a lifecycle event (``evt_...``)."""
    return new_id("evt")


def new_trace_id() -> str:
    """W3C / OpenTelemetry trace id: 32 lowercase hex characters, never all zero."""
    while True:
        value = os.urandom(16).hex()

        if value != "0" * 32:
            return value


def new_span_id() -> str:
    """W3C / OpenTelemetry span id: 16 lowercase hex characters, never all zero."""
    while True:
        value = os.urandom(8).hex()

        if value != "0" * 16:
            return value


# ----------------------------------------------------------------------
# Inspecting ids
# ----------------------------------------------------------------------


def is_valid_id(value: Any, prefix: str | None = None) -> bool:
    """True if ``value`` is a well-formed prefixed id (optionally with ``prefix``)."""
    if not isinstance(value, str):
        return False

    match = _ID_RE.match(value)

    if match is None:
        return False

    return prefix is None or match.group("prefix") == prefix


def id_prefix(value: str) -> str:
    """The prefix of an id (``"run"`` for ``run_...``).

    Raises:
        ValueError: ``value`` is not a well-formed prefixed id.
    """
    match = _ID_RE.match(value) if isinstance(value, str) else None

    if match is None:
        raise ValueError(f"Not a valid Orqestra id: {value!r}")

    return match.group("prefix")


def id_timestamp_ms(value: str) -> int:
    """Creation time of a prefixed id, in milliseconds since the Unix epoch.

    Raises:
        ValueError: ``value`` is not a well-formed prefixed id.
    """
    match = _ID_RE.match(value) if isinstance(value, str) else None

    if match is None:
        raise ValueError(f"Not a valid Orqestra id: {value!r}")

    number = 0

    for char in match.group("body")[:10]:
        number = (number << 5) | _DECODE[char]

    return number


# ----------------------------------------------------------------------
# Deterministic hashing and idempotency
# ----------------------------------------------------------------------


def _canonical_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)

    if isinstance(value, (bytes, bytearray)):
        return value.hex()

    return str(value)


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, non-ASCII kept.

    The same value always gives the same text regardless of dict insertion
    order, which is what hashing and idempotency need. Values JSON cannot
    represent (sets, bytes, dates, Decimals) are converted predictably instead
    of raising.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_canonical_default,
    )


def stable_hash(value: Any, *, length: int = 16) -> str:
    """Short, deterministic hex digest of any JSON-like value (SHA-256).

    Args:
        value: Anything ``canonical_json`` accepts.
        length: Number of hex characters to keep (1-64).
    """
    if not 1 <= length <= 64:
        raise ValueError("length must be between 1 and 64.")

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:length]


def idempotency_key(
    run_id: str,
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    step: str | int | None = None,
    occurrence: int = 0,
) -> str:
    """Deterministic key that makes a tool call safe to retry or resume.

    The key depends only on its inputs: the same run, step, tool and arguments
    give the same key every time, across processes and after a crash. Pass the
    key to the system the tool talks to (a payment API's idempotency header, a
    dedupe column) so a repeated call has no second effect.

    Args:
        run_id: The run this call belongs to.
        tool_name: Name of the tool.
        arguments: The call arguments (order does not matter).
        step: The step or iteration number. Distinguishes the same call made
            deliberately in two different steps.
        occurrence: Index among identical calls inside one step (two parallel
            calls with identical arguments need ``0`` and ``1``).

    Returns:
        ``idem_`` followed by 32 hex characters.
    """
    payload = {
        "run": run_id,
        "tool": tool_name,
        "args": dict(arguments or {}),
        "step": step,
        "n": occurrence,
    }

    return f"idem_{stable_hash(payload, length=32)}"