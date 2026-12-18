"""Side effects: did a tool act or not, how to find out, and how to take it back.

A tool with ``side_effects=True`` (a payment, an SMS, a database write) is run
under three rules, so a customer is never charged twice:

1. **Only a certain failure is a failure.** If the tool raised and it is certain
   the action did not happen (the connection was never made, the server refused
   the request with a 4xx, or the tool raised a ``ToolError`` itself), the model is
   told it failed and may try again. Anything else (a timeout, a connection that
   dropped after the request was sent, a 5xx, a crash in the tool's own code)
   leaves the outcome *unknown*.
2. **Unknown is checked, never retried blindly.** The tool's ``check`` function
   looks the action up (for example, the payment by its idempotency key) and
   answers with an ``Outcome``. Without a check, or when it cannot tell, the run
   stops with ``ToolOutcomeUnknownError``.
3. **What happened can be undone.** A tool's ``undo`` function reverses one
   completed action (a refund for a charge); ``ToolExecutor.undo`` runs them in
   reverse order when a later step fails.

>>> def find_payment(effect: oq.tools.SideEffect) -> oq.tools.Outcome:
...     payment = gateway.find(idempotency_key=effect.idempotency_key)
...     return Outcome.done(payment.id) if payment else Outcome.not_done()
>>> @oq.tool(side_effects=True, check=find_payment, undo=refund_payment)
... def charge(order_id: str, amount_ngn: int, ctx: ToolContext) -> str: ...
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from orqestra.core.context import SideEffect
from orqestra.core.errors import ToolArgumentsError, ToolError, ToolTimeoutError, error_from_exception

__all__ = [
    "CheckFunction",
    "KeyFunction",
    "Outcome",
    "OutcomeStatus",
    "SideEffect",
    "UndoFunction",
    "certainly_not_done",
]

OutcomeStatus = Literal["done", "not_done", "unknown"]


@dataclass(frozen=True, slots=True)
class Outcome:
    """What a tool's ``check`` function found out about an action that may or may not have happened.

    Build one with ``Outcome.done(result)``, ``Outcome.not_done()`` or ``Outcome.unknown()``.

    Attributes:
        status: ``done`` (it happened), ``not_done`` (it did not: safe to run, once, with the
            same idempotency key) or ``unknown`` (still cannot tell: the run stops).
        result: For ``done``: what the tool would have returned; the model is given this.
        reason: Why, in words, for the event log and for whoever resolves it.
    """

    status: OutcomeStatus
    result: Any = None
    reason: str | None = None

    @classmethod
    def done(cls, result: Any = None, *, reason: str | None = None) -> Outcome:
        """The action happened. ``result`` is given to the model as the tool's answer."""
        return cls("done", result, reason)

    @classmethod
    def not_done(cls, reason: str | None = None) -> Outcome:
        """The action did not happen, so it may run (once more, with the same idempotency key)."""
        return cls("not_done", None, reason)

    @classmethod
    def unknown(cls, reason: str | None = None) -> Outcome:
        """Still cannot tell. The run stops with ``ToolOutcomeUnknownError`` for a person to decide."""
        return cls("unknown", None, reason)


CheckFunction: TypeAlias = Callable[[SideEffect], "Outcome | Awaitable[Outcome]"]
"""Looks up whether an action happened. Gets the ``SideEffect`` (its ``result`` is ``None``)."""

UndoFunction: TypeAlias = Callable[[SideEffect], Any]
"""Reverses one completed action. Gets the ``SideEffect`` with the tool's ``result``; may be async.
Send ``effect.undo_key`` as the idempotency key of the reverse action."""

KeyFunction: TypeAlias = Callable[[Mapping[str, Any]], str]
"""Makes a business idempotency key from a call's arguments (``lambda a: f"refund:{a['order_id']}"``)."""


# ============================================================================
# CLASSIFYING FAILURES
# ============================================================================

# Exception class names (any library) that prove the request never left: no connection was made.
_NEVER_SENT = frozenset(
    {
        "connecterror",  # httpx: TCP or TLS connect failed
        "connecttimeout",
        "pooltimeout",  # httpx: waited for a free connection, sent nothing
        "connectionrefusederror",
        "clientconnectorerror",  # aiohttp
        "clientconnectorcertificateerror",
        "gaierror",  # DNS
        "proxyerror",
        "sslcertverificationerror",
        "invalidurl",
        "unsupportedprotocol",
        "localprotocolerror",  # httpx: the request could not be written
        "missingschema",  # requests
        "invalidschema",
    }
)

# Exception class names that mean the request may have reached the server before things went wrong.
_MAYBE_SENT = frozenset(
    {
        "readtimeout",
        "writetimeout",
        "readerror",
        "writeerror",
        "remoteprotocolerror",
        "serverdisconnectederror",
        "clientpayloaderror",
        "connectionreseterror",
        "connectionabortederror",
        "brokenpipeerror",
        "incompleteread",
        "chunkedencodingerror",
        "protocolerror",
        "timeoutexception",
        "timeouterror",
        "apitimeouterror",
        "apiconnectionerror",
        "connectionerror",
        "networkerror",
        "transporterror",
    }
)

# 4xx answers that do not prove the request was refused: a timeout and a conflict (often "already in progress").
_UNCERTAIN_STATUSES = frozenset({408, 409, 425})


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc

    while current is not None and id(current) not in seen and len(seen) < 16:
        seen.add(id(current))
        yield current
        raw = getattr(current, "raw_error", None)
        current = raw if isinstance(raw, BaseException) else (current.__cause__ or current.__context__)


def _transport(exc: BaseException) -> Literal["never_sent", "maybe_sent"] | None:
    for klass in type(exc).__mro__:  # the most specific class decides (ConnectTimeout before TimeoutException)
        name = klass.__name__.lower()

        if name in _NEVER_SENT:
            return "never_sent"

        if name in _MAYBE_SENT:
            return "maybe_sent"

    return None


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)

    if isinstance(status, int):
        return status

    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(response, "status", None)

    if isinstance(status, int):
        return status

    converted = error_from_exception(exc)
    status = getattr(converted, "status_code", None)

    return status if isinstance(status, int) else None


def certainly_not_done(exc: BaseException) -> bool:
    """Whether a side-effecting tool's exception proves the action did not happen.

    ``True`` only when:

    * the arguments were refused before the tool's function ran, or
    * the request never left (no connection, DNS failure, refused, bad URL), or
    * the server answered 4xx (except 408, 409, 425): it refused the request, or
    * the tool raised a ``ToolError`` itself, declaring the failure (a declined card),
      and nothing in its cause suggests the request was sent.

    Everything else (timeouts, dropped connections, 5xx, unexpected exceptions from
    the tool's own code) returns ``False``: the action may have happened.
    """
    if isinstance(exc, ToolArgumentsError):  # validated before the function is called
        return True

    links = list(_chain(exc))
    kinds = [_transport(link) for link in links]

    if "maybe_sent" in kinds:
        return False

    if "never_sent" in kinds:
        return True

    for link in links:
        status = _status(link)

        if status is not None:
            return 400 <= status < 500 and status not in _UNCERTAIN_STATUSES

    return _declared(exc)


def _declared(exc: BaseException) -> bool:
    """A ``ToolError`` the tool raised on purpose, not one Orqestra made from an unexpected exception."""
    if not isinstance(exc, ToolError) or isinstance(exc, ToolTimeoutError):
        return False

    raw = getattr(exc, "raw_error", None)

    return not (isinstance(raw, BaseException) and not isinstance(raw, ToolError))


# ============================================================================
# CALLING CHECK AND UNDO FUNCTIONS
# ============================================================================


async def call_user_function(function: Callable[[SideEffect], Any], effect: SideEffect, *, timeout: float | None) -> Any:
    """Call a sync (in a worker thread) or async ``check`` / ``undo`` function, with an optional timeout."""

    async def run() -> Any:
        if inspect.iscoroutinefunction(function):
            return await function(effect)

        value = await asyncio.to_thread(function, effect)

        return await value if inspect.isawaitable(value) else value

    return await asyncio.wait_for(run(), timeout) if timeout is not None else await run()
