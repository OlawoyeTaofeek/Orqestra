"""Hooks for the Orqestra SDK: code that runs *around* model calls, tool calls and runs.

Events and hooks look alike and are not the same thing:

* **Events** (``core.events``) *report* what happened. A subscriber cannot change
  the outcome and cannot break the run. They feed tracing, SQLite and dashboards.
* **Hooks** (this module) *intervene*. A hook sees an operation before or after it
  runs and may change it, replace it, skip it, or stop it. Guardrails, caching,
  redaction, approvals and policy checks are hooks.

Hook points
-----------
===============  ===================================  ==========================================
Point            Payload                              A hook may
===============  ===================================  ==========================================
``run.start``    ``RunStartPayload(input)``           replace the input, block
``run.end``      ``RunEndPayload(output, error)``     replace the output, block
``llm.before``   ``LLMBeforePayload(request)``        replace the request, short-circuit with a
                                                      ``ChatResponse`` (a cache hit), block
``llm.after``    ``LLMAfterPayload(request, response)``  replace the response, block
``llm.error``    ``LLMErrorPayload(request, error)``  recover with a ``ChatResponse``
``tool.before``  ``ToolBeforePayload(call)``          replace the arguments, short-circuit with a
                                                      result (a rejection), block
``tool.after``   ``ToolAfterPayload(call, result, is_error)``  replace the result, block
``tool.error``   ``ToolErrorPayload(call, error)``    recover with a result
===============  ===================================  ==========================================

What a hook returns
-------------------
Nothing (``None``) means "carry on". Otherwise a ``HookResult``:
``HookResult.replace(value)``, ``.short_circuit(value)``, ``.recover(value)`` or
``.block(reason)``. A hook that returns something its point does not accept raises
``HookError`` (a bug in the hook is reported, never silently ignored).

Example:
    >>> hooks = HookManager()
    >>> @hooks.before_llm(priority=10)
    ... def cap_tokens(payload: LLMBeforePayload) -> HookResult | None:
    ...     if (payload.request.max_tokens or 0) > 2000:
    ...         return HookResult.replace(payload.request.evolve(max_tokens=2000))
    >>> @hooks.before_tool(tools=["send_sms"])
    ... async def audit(payload: ToolBeforePayload, ctx: RunContext | None) -> None:
    ...     ...

Rules
-----
* **Order.** Higher ``priority`` runs first (default 0); equal priorities run in
  registration order. A ``replace`` feeds the next hook the new value; a
  ``short_circuit`` or ``recover`` ends the chain; a ``block`` raises
  ``GuardrailViolationError``.
* **Fail closed by default.** A hook that crashes or times out raises ``HookError``
  (``critical=True``). Set ``critical=False`` for observers (a logging hook) and
  its failure is reported as a ``hook.executed`` event with ``action="error"``
  and the run continues. An Orqestra error raised *on purpose* by a critical hook
  (``ToolPermissionDeniedError``, ``BudgetExceededError`` ...) passes through unchanged.
* **Sync or async**, with or without the ``RunContext`` argument.
  ``timeout`` is enforced for async hooks only (a sync hook cannot be interrupted).
* **Observable.** A hook that changes something, blocks or fails emits a
  ``hook.executed`` event; hooks that did nothing stay silent.
* **Cheap when empty.** With no hook registered for a point, dispatch returns at once.

Built-ins: ``add_guardrail`` (wraps a ``Guardrail`` at any stage), ``add_cache``
(response cache with a deterministic key) and ``require_approval`` (human approval
before a tool call), all of which are ordinary hooks.

This module imports only other ``core`` modules.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
import time
import weakref
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import (
    Any,
    Generic,
    Literal,
    TypeAlias,
    TypeVar,
    Union,
    cast,
    overload,
)

from .context import RunContext, current_run_context
from .errors import GuardrailViolationError, HookError, OrqestraError
from .events import (
    ApprovalRequested,
    ApprovalResolved,
    ErrorInfo,
    Event,
    GuardrailTriggered,
    HookExecuted,
)
from .ids import new_approval_id, stable_hash
from .messages import HumanMessage, Message, TextPart, ToolCall, coerce_messages
from .protocols import ApprovalHandler, Guardrail, GuardrailStage, ResponseCache
from .types import ChatRequest, ChatResponse

_MISSING: Any = ...
"""Default shown in the static ``__init__`` signatures below: "not given" (never evaluated at runtime)."""

__all__ = [
    "HOOK_POINTS",
    "HookFn",
    "HookManager",
    "HookPoint",
    "HookResult",
    "LLMAfterPayload",
    "LLMBeforeOutcome",
    "LLMBeforePayload",
    "LLMErrorPayload",
    "RunEndPayload",
    "RunStartPayload",
    "ToolAfterOutcome",
    "ToolAfterPayload",
    "ToolBeforeOutcome",
    "ToolBeforePayload",
    "ToolErrorPayload",
    "ToolRecovery",
    "request_cache_key",
]

HookPoint = Literal[
    "run.start", "run.end", "llm.before", "llm.after", "llm.error", "tool.before", "tool.after", "tool.error"
]
HOOK_POINTS: tuple[HookPoint, ...] = (
    "run.start",
    "run.end",
    "llm.before",
    "llm.after",
    "llm.error",
    "tool.before",
    "tool.after",
    "tool.error",
)

HookAction = Literal["continue", "replace", "short_circuit", "block", "recover"]

# ============================================================================
# PAYLOADS
# ============================================================================


@dataclass(frozen=True, slots=True)
class RunStartPayload:
    """``run.start``: the input a run was given (a string, messages or anything the caller passed)."""

    input: Any


@dataclass(frozen=True, slots=True)
class RunEndPayload:
    """``run.end``: the run's output, or the error that ended it."""

    output: Any
    error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class LLMBeforePayload:
    """``llm.before``: a model request about to be sent."""

    request: ChatRequest


@dataclass(frozen=True, slots=True)
class LLMAfterPayload:
    """``llm.after``: the response to a request."""

    request: ChatRequest
    response: ChatResponse


@dataclass(frozen=True, slots=True)
class LLMErrorPayload:
    """``llm.error``: a model call failed after every retry and fallback."""

    request: ChatRequest
    error: BaseException


@dataclass(frozen=True, slots=True)
class ToolBeforePayload:
    """``tool.before``: a tool call about to run."""

    call: ToolCall


@dataclass(frozen=True, slots=True)
class ToolAfterPayload:
    """``tool.after``: what a tool returned. ``is_error`` marks a result reporting a problem to the model."""

    call: ToolCall
    result: Any
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ToolErrorPayload:
    """``tool.error``: a tool raised."""

    call: ToolCall
    error: BaseException


# ============================================================================
# HOOK RESULTS
# ============================================================================


@dataclass(frozen=True, slots=True)
class HookResult:
    """A hook's decision. Build one with ``replace``, ``short_circuit``, ``recover`` or ``block``.

    ``is_error`` (for tool points) says whether a replacement or short-circuit
    result reports a failure to the model; ``None`` keeps the existing flag.
    """

    action: HookAction = "continue"
    value: Any = None
    reason: str | None = None
    is_error: bool | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def proceed(cls) -> HookResult:
        """Do nothing (same as returning ``None``)."""
        return cls()

    @classmethod
    def replace(cls, value: Any, *, is_error: bool | None = None) -> HookResult:
        """Continue with ``value`` in place of the request, response, arguments, result, input or output."""
        return cls("replace", value, is_error=is_error)

    @classmethod
    def short_circuit(cls, value: Any, *, is_error: bool | None = None) -> HookResult:
        """Skip the operation and use ``value`` as its result (``llm.before``: a ``ChatResponse``)."""
        return cls("short_circuit", value, is_error=is_error)

    @classmethod
    def recover(cls, value: Any, *, is_error: bool | None = None) -> HookResult:
        """Swallow the error and use ``value`` as the operation's result (``*.error`` points)."""
        return cls("recover", value, is_error=is_error)

    @classmethod
    def block(
        cls,
        reason: str,
        *,
        guardrail: str = "",
        stage: GuardrailStage | None = None,
        categories: Sequence[str] = (),
    ) -> HookResult:
        """Stop with ``GuardrailViolationError(reason)``. Never put the offending content in ``reason``."""
        return cls(
            "block",
            reason=reason,
            details={"guardrail": guardrail, "stage": stage, "categories": list(categories)},
        )


HookReturn: TypeAlias = HookResult | None
_Ret: TypeAlias = Union[Awaitable[HookReturn], HookReturn]  # noqa: UP007
P = TypeVar("P")

HookFn: TypeAlias = Union[Callable[[P], _Ret], Callable[[P, RunContext | None], _Ret]]  # noqa: UP007
"""A hook: ``f(payload)`` or ``f(payload, ctx)``, sync or async, returning ``None`` or a ``HookResult``."""

_ALLOWED: dict[HookPoint, frozenset[str]] = {
    "run.start": frozenset({"replace", "block"}),
    "run.end": frozenset({"replace", "block"}),
    "llm.before": frozenset({"replace", "short_circuit", "block"}),
    "llm.after": frozenset({"replace", "block"}),
    "llm.error": frozenset({"recover"}),
    "tool.before": frozenset({"replace", "short_circuit", "block"}),
    "tool.after": frozenset({"replace", "block"}),
    "tool.error": frozenset({"recover"}),
}

_BLOCK_STAGE: dict[HookPoint, GuardrailStage] = {
    "run.start": "input",
    "llm.before": "input",
    "llm.after": "output",
    "run.end": "output",
    "tool.before": "tool_input",
    "tool.after": "tool_output",
}

# ============================================================================
# OUTCOMES
# ============================================================================


@dataclass(frozen=True, slots=True)
class LLMBeforeOutcome:
    """Result of ``llm.before`` hooks: the (possibly changed) request, and a response if one short-circuited."""

    request: ChatRequest
    response: ChatResponse | None = None

    @property
    def short_circuited(self) -> bool:
        return self.response is not None


@dataclass(frozen=True, slots=True)
class ToolBeforeOutcome:
    """Result of ``tool.before`` hooks: the (possibly changed) call, and a result if the call was skipped."""

    call: ToolCall
    short_circuited: bool = False
    result: Any = None
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ToolAfterOutcome:
    """Result of ``tool.after`` hooks."""

    result: Any
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ToolRecovery:
    """A ``tool.error`` hook recovered: use ``result`` instead of failing."""

    result: Any
    is_error: bool = False


# ============================================================================
# REGISTRATION
# ============================================================================


def _accepts_context(fn: Callable[..., Any]) -> bool:
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True

    positional = [
        p for p in parameters if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    return len(positional) >= 2 or any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters)


@dataclass(slots=True)
class _Registration:
    point: HookPoint
    fn: Callable[..., Any]
    name: str
    priority: int
    critical: bool
    timeout: float | None
    tools: frozenset[str] | None
    when: Callable[[Any], bool] | None
    order: int
    wants_context: bool


class _Registrar(Generic[P]):
    """``hooks.before_llm`` and friends: register directly or as a decorator, with options or without."""

    __slots__ = ("_manager", "_point")

    def __init__(self, manager: HookManager, point: HookPoint) -> None:
        self._manager: HookManager = manager
        self._point: HookPoint = point

    @overload
    def __call__(self, fn: HookFn[P], /) -> HookFn[P]: ...

    @overload
    def __call__(
        self,
        fn: HookFn[P],
        /,
        *,
        name: str | None = _MISSING,
        priority: int = _MISSING,
        critical: bool = _MISSING,
        timeout: float | None = _MISSING,
        tools: Collection[str] | None = _MISSING,
        when: Callable[[P], bool] | None = _MISSING,
    ) -> HookFn[P]: ...

    @overload
    def __call__(
        self,
        fn: None = None,
        /,
        *,
        name: str | None = _MISSING,
        priority: int = _MISSING,
        critical: bool = _MISSING,
        timeout: float | None = _MISSING,
        tools: Collection[str] | None = _MISSING,
        when: Callable[[P], bool] | None = _MISSING,
    ) -> Callable[[HookFn[P]], HookFn[P]]: ...

    def __call__(
        self,
        fn: HookFn[P] | None = None,
        /,
        *,
        name: str | None = None,
        priority: int = 0,
        critical: bool = True,
        timeout: float | None = None,
        tools: Collection[str] | None = None,
        when: Callable[[P], bool] | None = None,
    ) -> Any:
        def register(target: HookFn[P]) -> HookFn[P]:
            self._manager.register(
                self._point,
                cast("Callable[..., Any]", target),
                name=name,
                priority=priority,
                critical=critical,
                timeout=timeout,
                tools=tools,
                when=cast("Callable[[Any], bool] | None", when),
            )

            return target

        return register(fn) if fn is not None else register


_CONTINUE = HookResult()


@dataclass(slots=True)
class _Outcome:
    value: Any
    ended: bool = False
    result: Any = None
    is_error: bool | None = None


# ============================================================================
# THE MANAGER
# ============================================================================


class HookManager:
    """Your code around every model call and tool call.

    A hook can watch (logging, metrics), change a request, answer from a cache, recover from an error, or
    block. Register hooks with the decorators ``before_llm``, ``after_llm``, ``on_llm_error``,
    ``before_tool``, ``after_tool``, ``on_tool_error``, ``on_run_start`` and ``on_run_end``, or with
    ``register(point, fn)``. Then give the manager to a client: ``oq.LLM(..., hooks=hooks)``, or
    ``oq.Agent(..., hooks=hooks)``.

    A hook returns ``None`` to change nothing, or a ``HookResult`` (``oq.hooks.HookResult.replace(...)``,
    ``.block(...)``...). Hooks run in ``priority`` order. A hook that raises stops the run (fail closed);
    register logging hooks with ``critical=False`` so their failures are only reported.

    The runtime calls the ``run_*``, ``llm_*`` and ``tool_*`` methods; application code rarely does.

    Example:
        ```python
        import orqestra as oq

        hooks = oq.HookManager()


        @hooks.before_llm(priority=10)
        def cap_tokens(payload):
            if (payload.request.max_tokens or 0) > 2000:
                return oq.hooks.HookResult.replace(payload.request.evolve(max_tokens=2000))


        @hooks.after_tool(critical=False)
        def log_tool(payload):
            print("tool finished:", payload.call.name)


        llm = oq.LLM("openai:gpt-4o-mini", hooks=hooks)
        ```
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._registrations: list[_Registration] = []
        self._counter = 0
        self.on_run_start: _Registrar[RunStartPayload] = _Registrar(self, "run.start")
        self.on_run_end: _Registrar[RunEndPayload] = _Registrar(self, "run.end")
        self.before_llm: _Registrar[LLMBeforePayload] = _Registrar(self, "llm.before")
        self.after_llm: _Registrar[LLMAfterPayload] = _Registrar(self, "llm.after")
        self.on_llm_error: _Registrar[LLMErrorPayload] = _Registrar(self, "llm.error")
        self.before_tool: _Registrar[ToolBeforePayload] = _Registrar(self, "tool.before")
        self.after_tool: _Registrar[ToolAfterPayload] = _Registrar(self, "tool.after")
        self.on_tool_error: _Registrar[ToolErrorPayload] = _Registrar(self, "tool.error")

    # ------------------------------------------------------------ registry
    def register(
        self,
        point: HookPoint,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        priority: int = 0,
        critical: bool = True,
        timeout: float | None = None,
        tools: Collection[str] | None = None,
        when: Callable[[Any], bool] | None = None,
    ) -> None:
        """Register ``fn`` at ``point``.

        Args:
            name: Shown in events and errors (defaults to the function's name).
            priority: Higher runs first.
            critical: ``True``: a crash or timeout raises ``HookError``. ``False``: it is reported and ignored.
            timeout: Seconds an async hook may take.
            tools: Only run for these tool names (tool points only).
            when: Only run when ``when(payload)`` is true.

        Raises:
            ValueError: Unknown point, a non-callable, ``tools`` on a non-tool point, or a bad timeout.
        """
        if point not in HOOK_POINTS:
            raise ValueError(f"Unknown hook point {point!r}. Choose from: {', '.join(HOOK_POINTS)}.")

        if not callable(fn):
            raise ValueError("A hook must be callable.")

        if tools is not None and not point.startswith("tool."):
            raise ValueError("`tools` only applies to tool.* hook points.")

        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive.")

        with self._lock:
            self._counter += 1
            self._registrations.append(
                _Registration(
                    point=point,
                    fn=fn,
                    name=name or str(getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)),
                    priority=priority,
                    critical=critical,
                    timeout=timeout,
                    tools=frozenset(tools) if tools is not None else None,
                    when=when,
                    order=self._counter,
                    wants_context=_accepts_context(fn),
                )
            )

    def remove(self, target: Callable[..., Any] | str) -> int:
        """Unregister by function or by name. Returns how many registrations were removed."""
        with self._lock:
            keep = [
                r for r in self._registrations if not (r.name == target if isinstance(target, str) else r.fn is target)
            ]
            removed = len(self._registrations) - len(keep)
            self._registrations = keep

            return removed

    def clear(self) -> None:
        with self._lock:
            self._registrations.clear()

    def names(self, point: HookPoint | None = None) -> list[str]:
        """Hook names in execution order (all points, or just ``point``)."""
        regs = self._snapshot(point) if point else sorted(self._all(), key=lambda r: (HOOK_POINTS.index(r.point), -r.priority, r.order))

        return [r.name for r in regs]

    def __len__(self) -> int:
        return len(self._registrations)

    def __bool__(self) -> bool:
        return bool(self._registrations)

    def copy(self) -> HookManager:
        """An independent manager with the same hooks."""
        other = HookManager()
        other.extend(self)

        return other

    def extend(self, other: HookManager) -> HookManager:
        """Add every hook of ``other`` after this manager's (priorities still decide order). Returns ``self``."""
        for reg in other._all():
            self.register(
                reg.point,
                reg.fn,
                name=reg.name,
                priority=reg.priority,
                critical=reg.critical,
                timeout=reg.timeout,
                tools=reg.tools,
                when=reg.when,
            )

        return self

    def _all(self) -> list[_Registration]:
        with self._lock:
            return list(self._registrations)

    def _snapshot(self, point: HookPoint) -> list[_Registration]:
        return sorted((r for r in self._all() if r.point == point), key=lambda r: (-r.priority, r.order))

    # ----------------------------------------------------------- dispatch
    @staticmethod
    def _emit(ctx: RunContext | None, event: Event) -> None:
        if ctx is not None:
            ctx.emit(event)

    async def _invoke(self, reg: _Registration, payload: Any, ctx: RunContext | None) -> HookResult:
        started = time.perf_counter()

        try:
            outcome = reg.fn(payload, ctx) if reg.wants_context else reg.fn(payload)

            if inspect.isawaitable(outcome):
                outcome = await (asyncio.wait_for(outcome, reg.timeout) if reg.timeout else outcome)
        except asyncio.CancelledError:
            raise
        except (TimeoutError, Exception) as exc:
            self._emit(
                ctx,
                HookExecuted(
                    hook=reg.name,
                    point=reg.point,
                    action="error",
                    duration_ms=(time.perf_counter() - started) * 1000,
                    error=ErrorInfo.from_exception(exc),
                ),
            )

            if not reg.critical:
                return _CONTINUE

            if isinstance(exc, OrqestraError):
                raise

            timed_out = isinstance(exc, asyncio.TimeoutError) and reg.timeout is not None
            what = f"timed out after {reg.timeout}s" if timed_out else f"raised {type(exc).__name__}: {exc}"

            raise HookError(f"Hook {reg.name!r} at {reg.point} {what}.", hook=reg.name, point=reg.point, raw_error=exc) from exc

        if outcome is None:
            return _CONTINUE

        if not isinstance(outcome, HookResult):
            raise HookError(
                f"Hook {reg.name!r} at {reg.point} returned {type(outcome).__name__}; return None or a HookResult.",
                hook=reg.name,
                point=reg.point,
            )

        return outcome

    @staticmethod
    def _check(reg: _Registration, result: HookResult) -> None:
        allowed = _ALLOWED[reg.point]

        if result.action not in allowed:
            raise HookError(
                f"Hook {reg.name!r} at {reg.point} asked to {result.action!r}, which this point does not accept "
                f"(allowed: {', '.join(sorted(allowed))}).",
                hook=reg.name,
                point=reg.point,
            )

        expected: type | tuple[type, ...] | None = None

        if reg.point == "llm.before":
            expected = ChatRequest if result.action == "replace" else ChatResponse if result.action == "short_circuit" else None
        elif reg.point in {"llm.after", "llm.error"} and result.action in {"replace", "recover"}:
            expected = ChatResponse
        elif reg.point == "tool.before" and result.action == "replace":
            expected = Mapping

        if expected is not None and not isinstance(result.value, expected):
            names = expected.__name__ if isinstance(expected, type) else "/".join(t.__name__ for t in expected)

            raise HookError(
                f"Hook {reg.name!r} at {reg.point} returned a {type(result.value).__name__} to {result.action!r}; "
                f"a {names} is required.",
                hook=reg.name,
                point=reg.point,
            )

    async def _dispatch(
        self,
        point: HookPoint,
        value: Any,
        make_payload: Callable[[Any], Any],
        ctx: RunContext | None,
        *,
        tool_name: str | None = None,
    ) -> _Outcome:
        registrations = self._snapshot(point)

        if not registrations:
            return _Outcome(value)

        ctx = ctx if ctx is not None else current_run_context()
        outcome = _Outcome(value)

        for reg in registrations:
            payload = make_payload(outcome.value)

            if reg.tools is not None and tool_name not in reg.tools:
                continue

            if reg.when is not None and not reg.when(payload):
                continue

            started = time.perf_counter()
            result = await self._invoke(reg, payload, ctx)

            if result.action == "continue":
                continue

            self._check(reg, result)
            self._emit(
                ctx,
                HookExecuted(
                    hook=reg.name,
                    point=reg.point,
                    action=result.action,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    detail=result.reason,
                ),
            )

            if result.action == "replace":
                # tool.before hooks replace the *arguments*; the call keeps its id and name.
                outcome.value = (
                    outcome.value.evolve(arguments=dict(result.value)) if point == "tool.before" else result.value
                )

                if result.is_error is not None:
                    outcome.is_error = result.is_error
            elif result.action in {"short_circuit", "recover"}:
                outcome.ended, outcome.result = True, result.value
                outcome.is_error = result.is_error if result.is_error is not None else outcome.is_error

                return outcome
            else:  # block
                stage = result.details.get("stage") or _BLOCK_STAGE.get(point)

                raise GuardrailViolationError(
                    result.reason or None,
                    guardrail=result.details.get("guardrail") or reg.name,
                    stage=stage,
                    categories=result.details.get("categories") or (),
                )

        return outcome

    # ------------------------------------------------------- run lifecycle
    async def run_start(self, input: Any, ctx: RunContext | None = None) -> Any:
        """Run ``run.start`` hooks; returns the (possibly replaced) input."""
        return (await self._dispatch("run.start", input, RunStartPayload, ctx)).value

    async def run_end(self, output: Any, error: BaseException | None = None, ctx: RunContext | None = None) -> Any:
        """Run ``run.end`` hooks; returns the (possibly replaced) output."""
        return (await self._dispatch("run.end", output, lambda v: RunEndPayload(v, error), ctx)).value

    # ---------------------------------------------------------- model calls
    async def llm_before(self, request: ChatRequest, ctx: RunContext | None = None) -> LLMBeforeOutcome:
        """Run ``llm.before`` hooks. If one short-circuits, the outcome carries its response."""
        out = await self._dispatch("llm.before", request, LLMBeforePayload, ctx)

        return LLMBeforeOutcome(cast("ChatRequest", out.value), cast("ChatResponse", out.result) if out.ended else None)

    async def llm_after(self, request: ChatRequest, response: ChatResponse, ctx: RunContext | None = None) -> ChatResponse:
        """Run ``llm.after`` hooks; returns the (possibly replaced) response."""
        out = await self._dispatch("llm.after", response, lambda v: LLMAfterPayload(request, v), ctx)

        return cast("ChatResponse", out.value)

    async def llm_error(
        self, request: ChatRequest, error: BaseException, ctx: RunContext | None = None
    ) -> ChatResponse | None:
        """Run ``llm.error`` hooks. A response if one recovered, else ``None`` (the caller re-raises)."""
        out = await self._dispatch("llm.error", error, lambda v: LLMErrorPayload(request, error), ctx)

        return cast("ChatResponse", out.result) if out.ended else None

    # ---------------------------------------------------------- tool calls
    async def tool_before(self, call: ToolCall, ctx: RunContext | None = None) -> ToolBeforeOutcome:
        """Run ``tool.before`` hooks. May change the arguments or skip the call with a result."""
        out = await self._dispatch("tool.before", call, ToolBeforePayload, ctx, tool_name=call.name)

        if out.ended:
            return ToolBeforeOutcome(cast("ToolCall", out.value), True, out.result, bool(out.is_error))

        return ToolBeforeOutcome(cast("ToolCall", out.value))

    async def tool_after(
        self, call: ToolCall, result: Any, is_error: bool = False, ctx: RunContext | None = None
    ) -> ToolAfterOutcome:
        """Run ``tool.after`` hooks; returns the (possibly replaced) result."""
        out = await self._dispatch(
            "tool.after", result, lambda v: ToolAfterPayload(call, v, is_error), ctx, tool_name=call.name
        )

        return ToolAfterOutcome(out.value, is_error if out.is_error is None else out.is_error)

    async def tool_error(self, call: ToolCall, error: BaseException, ctx: RunContext | None = None) -> ToolRecovery | None:
        """Run ``tool.error`` hooks. A ``ToolRecovery`` if one recovered, else ``None`` (the caller handles the error)."""
        out = await self._dispatch("tool.error", error, lambda v: ToolErrorPayload(call, error), ctx, tool_name=call.name)

        return ToolRecovery(out.result, bool(out.is_error)) if out.ended else None

    # ------------------------------------------------------------ built-ins
    def add_guardrail(
        self,
        guardrail: Guardrail,
        *,
        stages: Iterable[GuardrailStage] = ("input", "output"),
        priority: int = 100,
        critical: bool = True,
        timeout: float | None = None,
    ) -> None:
        """Apply a ``Guardrail`` at the given stages.

        * ``input``: what the user wrote, on its way to a model. Checked at ``run.start`` (the new message) and at
          ``llm.before`` (every user message of the request, so plain ``chat`` and ``stream`` calls and older history are
          covered too). One run checks the same text once. A redaction rewrites the text of that message and keeps its
          images and files; their content is not inspected.
        * ``output``: the assistant's text at ``llm.after`` (a redaction replaces the message text and drops reasoning parts).
        * ``tool_input``: a tool call's arguments at ``tool.before`` (cannot be redacted, so a redaction blocks).
        * ``tool_output``: a tool's result at ``tool.after`` (a redaction replaces the result).

        A verdict other than ``allow`` emits ``guardrail.triggered``; ``block`` raises
        ``GuardrailViolationError``. Guardrails run before other hooks (priority 100).
        """
        name = getattr(guardrail, "name", type(guardrail).__name__)

        async def verdict(text: str, stage: GuardrailStage, ctx: RunContext | None) -> tuple[HookResult | None, str | None]:
            result = await guardrail.check(text, stage=stage)

            if result.action == "allow":
                return None, None

            self._emit(ctx, GuardrailTriggered(guardrail=name, stage=stage, action=result.action, detail=result.reason))

            if result.action == "warn":
                return None, None

            categories = result.details.get("categories", ()) if isinstance(result.details, Mapping) else ()

            if result.action == "block" or result.content is None:
                reason = result.reason or f"Blocked by guardrail '{name}'."

                return HookResult.block(reason, guardrail=name, stage=stage, categories=categories), None

            return None, result.content

        seen: weakref.WeakKeyDictionary[RunContext, dict[str, str | None]] = weakref.WeakKeyDictionary()

        async def input_verdict(text: str, ctx: RunContext | None) -> tuple[HookResult | None, str | None]:
            """``verdict`` for user text, asked once per run: a tool loop sends the same messages again at every step."""
            known = seen.setdefault(ctx, {}) if ctx is not None else {}

            if text in known:
                return None, known[text]

            blocked, cleaned = await verdict(text, "input", ctx)

            if blocked is None:
                known[text] = cleaned

                if cleaned is not None:
                    known[cleaned] = None  # the guardrail's own output needs no second look

            return blocked, cleaned

        for stage in dict.fromkeys(stages):
            label = f"guardrail:{name}:{stage}"

            if stage == "input":

                async def check_input(payload: RunStartPayload, ctx: RunContext | None) -> HookReturn:
                    blocked, cleaned = await input_verdict(_input_text(payload.input), ctx)

                    return blocked or (HookResult.replace(_redact_input(payload.input, cleaned)) if cleaned is not None else None)

                async def check_request(payload: LLMBeforePayload, ctx: RunContext | None) -> HookReturn:
                    messages = list(payload.request.messages)
                    changed = False

                    for index, message in enumerate(messages):
                        if not isinstance(message, HumanMessage) or not message.text:
                            continue

                        blocked, cleaned = await input_verdict(message.text, ctx)

                        if blocked is not None:
                            return blocked

                        if cleaned is not None:
                            messages[index] = _with_text(message, cleaned)
                            changed = True

                    return HookResult.replace(payload.request.evolve(messages=messages)) if changed else None

                self.register("run.start", check_input, name=label, priority=priority, critical=critical, timeout=timeout)
                self.register("llm.before", check_request, name=label, priority=priority, critical=critical, timeout=timeout)
            elif stage == "output":

                async def check_output(payload: LLMAfterPayload, ctx: RunContext | None) -> HookReturn:
                    blocked, cleaned = await verdict(payload.response.text, "output", ctx)

                    if blocked or cleaned is None:
                        return blocked

                    message = payload.response.message.evolve(content=cleaned)

                    return HookResult.replace(payload.response.evolve(message=message))

                self.register("llm.after", check_output, name=label, priority=priority, critical=critical, timeout=timeout)
            elif stage == "tool_input":

                async def check_tool_input(payload: ToolBeforePayload, ctx: RunContext | None) -> HookReturn:
                    blocked, cleaned = await verdict(_json_text(payload.call.arguments), "tool_input", ctx)

                    if cleaned is not None:  # arguments cannot be rewritten safely: fail closed
                        return HookResult.block(
                            f"Guardrail '{name}' wanted to redact tool arguments, which is not supported.",
                            guardrail=name,
                            stage="tool_input",
                        )

                    return blocked

                self.register("tool.before", check_tool_input, name=label, priority=priority, critical=critical, timeout=timeout)
            elif stage == "tool_output":

                async def check_tool_output(payload: ToolAfterPayload, ctx: RunContext | None) -> HookReturn:
                    blocked, cleaned = await verdict(_json_text(payload.result), "tool_output", ctx)

                    return blocked or (HookResult.replace(cleaned) if cleaned is not None else None)

                self.register("tool.after", check_tool_output, name=label, priority=priority, critical=critical, timeout=timeout)
            else:
                raise ValueError(f"Unknown guardrail stage {stage!r}.")

    def add_cache(
        self,
        cache: ResponseCache,
        *,
        key: Callable[[ChatRequest], str] | None = None,
        only_deterministic: bool = True,
        ttl_seconds: float | None = None,
        priority: int = -100,
    ) -> None:
        """Serve and store model responses through ``cache``.

        A hit short-circuits the call (``provider_data["cache"] == "hit"``, no cost, no
        provider request). Streaming requests are never cached. With
        ``only_deterministic`` (the default) only requests with ``temperature=0`` are
        cached, because a sampled answer is not the answer to ask for again. The
        default key (``request_cache_key``) covers everything that changes the
        answer and nothing that does not (request ids, metadata, timeouts).
        Cache hooks run late (priority -100) so guardrails have already rewritten the request.
        """
        make_key = key or request_cache_key

        def eligible(request: ChatRequest) -> bool:
            return not request.stream and (not only_deterministic or request.temperature == 0)

        async def lookup(payload: LLMBeforePayload) -> HookReturn:
            if not eligible(payload.request):
                return None

            cached = await cache.get(make_key(payload.request))

            if cached is None:
                return None

            hit = cached.evolve(
                request_id=payload.request.request_id,
                attempts=[],
                latency_ms=0.0,
                usage=cached.usage.evolve(cost_usd=0.0),
                provider_data={**cached.provider_data, "cache": "hit"},
            )

            return HookResult.short_circuit(hit)

        async def store(payload: LLMAfterPayload) -> HookReturn:
            if payload.response.provider_data.get("cache") == "hit" or not eligible(payload.request):
                return None

            if payload.response.finish_reason in {"stop", "tool_calls"}:
                await cache.set(make_key(payload.request), payload.response, ttl_seconds=ttl_seconds)

            return None

        self.register("llm.before", lookup, name="cache:lookup", priority=priority, critical=False)
        self.register("llm.after", store, name="cache:store", priority=priority, critical=False)

    def require_approval(
        self,
        handler: ApprovalHandler,
        *,
        tools: Collection[str] | None = None,
        predicate: Callable[[ToolCall], bool] | None = None,
        reason: str | None = None,
        priority: int = 50,
        timeout: float | None = None,
    ) -> None:
        """Ask ``handler`` before running a tool call (all tools, ``tools``, or when ``predicate(call)`` is true).

        Emits ``approval.requested`` and ``approval.resolved``. *Approved* runs the call;
        *modified* runs it with the human's arguments; *rejected* skips the call and tells
        the model so (an error result), so it can explain or try something else. A handler
        that times out raises ``ApprovalExpiredError``.
        """

        async def ask(payload: ToolBeforePayload, ctx: RunContext | None) -> HookReturn:
            call = payload.call

            if predicate is not None and not predicate(call):
                return None

            approval_id = new_approval_id()
            requested = ApprovalRequested(
                approval_id=approval_id, call_id=call.id, tool_name=call.name, arguments=call.arguments, reason=reason
            )
            self._emit(ctx, requested)
            decision = await handler.request(requested)
            self._emit(
                ctx,
                ApprovalResolved(
                    approval_id=approval_id,
                    decision=decision.decision,
                    decided_by=decision.decided_by,
                    reason=decision.reason,
                ),
            )

            if decision.decision == "rejected":
                who = decision.decided_by or "a reviewer"
                why = f": {decision.reason}" if decision.reason else "."

                return HookResult.short_circuit(f"The call to {call.name} was rejected by {who}{why}", is_error=True)

            if decision.decision == "modified" and decision.arguments is not None:
                return HookResult.replace(dict(decision.arguments))

            return None

        self.register("tool.before", ask, name="approval", priority=priority, tools=tools, timeout=timeout)


# ============================================================================
# HELPERS
# ============================================================================

_CACHE_DROP = ("request_id", "idempotency_key", "stream", "metadata", "user", "timeout")


def request_cache_key(request: ChatRequest) -> str:
    """Deterministic cache key for a request: everything that changes the answer, nothing that does not.

    Excludes request ids, the idempotency key, ``stream``, ``metadata``, ``user``,
    ``timeout`` and per-message ids and metadata. Two requests with the same model,
    messages, sampling settings, tools, response format and reasoning settings
    share a key.
    """
    data = request.to_dict(mode="json")

    for name in _CACHE_DROP:
        data.pop(name, None)

    data["messages"] = [
        {k: v for k, v in message.items() if k not in {"id", "metadata", "provider_data"}} for message in data["messages"]
    ]

    return f"chat_{stable_hash(data, length=40)}"


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value

    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _input_text(value: Any) -> str:
    """The text a user supplied: a string as is, or the last user message of a conversation."""
    if isinstance(value, str):
        return value

    try:
        messages = coerce_messages(value)
    except Exception:  # not message-like input: guardrails see its JSON form
        return _json_text(value)

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text

    return ""


def _with_text(message: Message, text: str) -> Message:
    """``message`` with its text replaced by ``text``; images, audio and files stay."""
    if isinstance(message.content, str):
        return message.evolve(content=text)

    others = [part for part in message.content if not isinstance(part, TextPart)]

    return message.evolve(content=[TextPart(text=text), *others] if others else text)


def _redact_input(original: Any, cleaned: str) -> Any:
    """``original`` with the user text replaced by ``cleaned``."""
    if isinstance(original, str):
        return cleaned

    messages: list[Message] = list(coerce_messages(original))

    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            messages[index] = _with_text(messages[index], cleaned)

            break

    return messages
