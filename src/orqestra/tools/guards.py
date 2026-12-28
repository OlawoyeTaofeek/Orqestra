# src/orqestra/tools/guards.py
"""Tool guards: rules that decide whether a tool call may run.

A guard looks at *which tool* is being called, with *what arguments*, in *which
run*, and answers allow, ask a human, or deny. They are the permission layer of
the executor and are separate from the other two safety mechanisms:

* ``Guardrail`` (in ``core``) inspects *text* for harmful content (PII, prompt injection).
* Hooks run your own code around a call and may change it.
* A guard enforces *policy*: "support agents may not call ``refund``",
  "at most 5 SMS per run", "refunds over 100 need a human".

>>> executor = ToolExecutor(
...     tools,
...     guards=[
...         DenyTools(tags=["admin"]),
...         CallLimit(5, tool="send_sms"),
...         ArgumentGuard("refund", when=lambda a: a["amount"] > 100, action="ask", reason="Large refund"),
...     ],
... )

Several guards combine strictly: any ``deny`` wins, then any ``ask``, else allow.
A guard that crashes counts as ``deny`` (fail closed): a broken permission check
must never let a call through.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from orqestra.core.blocks import ToolCall
from orqestra.core.protocols import Tool

if TYPE_CHECKING:
    from orqestra.core.context import RunContext
    from orqestra.tools.decorator import ToolPolicy

__all__ = [
    "AllowTools",
    "ArgumentGuard",
    "CallLimit",
    "DenyTools",
    "FunctionGuard",
    "GuardAction",
    "GuardDecision",
    "GuardRequest",
    "ReadOnly",
    "ToolGuard",
    "evaluate_guards",
]

GuardAction = Literal["allow", "ask", "deny"]


@dataclass(frozen=True, slots=True)
class GuardRequest:
    """Everything a guard may look at.

    Attributes:
        call: The tool call, with its final arguments (after ``tool.before`` hooks).
        tool: The tool about to run.
        policy: Its ``ToolPolicy`` (tags, side effects ...).
        context: The run, or ``None`` when the executor was called outside one.
    """

    call: ToolCall
    tool: Tool
    policy: ToolPolicy
    context: RunContext | None = None

    @property
    def arguments(self) -> Mapping[str, Any]:
        return self.call.arguments

    @property
    def tool_name(self) -> str:
        return self.call.name

    @property
    def run_id(self) -> str | None:
        return self.context.run_id if self.context is not None else None


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """A guard's verdict. Build with ``allow()``, ``ask(reason)`` or ``deny(reason)``."""

    action: GuardAction = "allow"
    reason: str | None = None
    guard: str = ""

    @classmethod
    def allow(cls, guard: str = "") -> GuardDecision:
        return cls("allow", None, guard)

    @classmethod
    def ask(cls, reason: str, guard: str = "") -> GuardDecision:
        """Require a human's approval, whatever the tool's own policy says."""
        return cls("ask", reason, guard)

    @classmethod
    def deny(cls, reason: str, guard: str = "") -> GuardDecision:
        return cls("deny", reason, guard)

    @property
    def allowed(self) -> bool:
        return self.action != "deny"


@runtime_checkable
class ToolGuard(Protocol):
    """Anything with a ``name`` and a ``check`` (sync or async) is a guard."""

    @property
    def name(self) -> str: ...

    def check(self, request: GuardRequest) -> GuardDecision | Awaitable[GuardDecision]: ...


# ============================================================================
# COMBINING
# ============================================================================


async def evaluate_guards(guards: Iterable[ToolGuard], request: GuardRequest) -> GuardDecision:
    """Run guards in order and combine: first ``deny`` wins; else the first ``ask``; else allow.

    A guard that raises, or returns something that is not a ``GuardDecision``,
    produces a ``deny`` that names the guard.
    """
    asked: GuardDecision | None = None

    for guard in guards:
        name = _name_of(guard)

        try:
            outcome = guard.check(request)
            decision = await outcome if inspect.isawaitable(outcome) else outcome
        except Exception as exc:
            return GuardDecision.deny(f"Guard '{name}' failed ({type(exc).__name__}: {exc}), so the call was refused.", name)

        if not isinstance(decision, GuardDecision):
            return GuardDecision.deny(
                f"Guard '{name}' returned {type(decision).__name__} instead of a GuardDecision, so the call was refused.", name
            )

        decision = decision if decision.guard else GuardDecision(decision.action, decision.reason, name)

        if decision.action == "deny":
            return decision

        if decision.action == "ask" and asked is None:
            asked = decision

    return asked if asked is not None else GuardDecision.allow()


def _name_of(guard: object) -> str:
    name = getattr(guard, "name", None)

    return name if isinstance(name, str) and name else type(guard).__name__


def _matches(request: GuardRequest, names: Collection[str], tags: Collection[str]) -> bool:
    return request.tool_name in names or bool(set(tags) & set(request.policy.tags))


# ============================================================================
# BUILT-IN GUARDS
# ============================================================================


class AllowTools:
    """Only the named tools (or tools carrying one of the tags) may run; everything else is denied.

    Guards are permission rules, given to an agent or tool loop with ``guards=[...]``. They run before every
    tool call; a denied call is not run, and the model is told why so it can do something else.

    Example:
        ```python
        import orqestra as oq

        agent = oq.Agent("openai:gpt-4o-mini", tools=[find_order, refund], guards=[oq.AllowTools(["find_order"])])
        oq.AllowTools(tags=["read"])   # only tools declared with tags=["read"]
        ```
    """

    name = "allow_tools"

    def __init__(self, names: Iterable[str] = (), *, tags: Iterable[str] = ()) -> None:
        self.names = frozenset(names)
        self.tags = frozenset(tags)

        if not self.names and not self.tags:
            raise ValueError("AllowTools needs at least one name or tag; with none it would deny every call.")

    def check(self, request: GuardRequest) -> GuardDecision:
        if _matches(request, self.names, self.tags):
            return GuardDecision.allow(self.name)

        return GuardDecision.deny(f"Tool '{request.tool_name}' is not permitted here.", self.name)


class DenyTools:
    """The named tools (and tools carrying one of the tags) may not run. Every other tool may.

    Example:
        ```python
        import orqestra as oq

        agent = oq.Agent("openai:gpt-4o-mini", tools=[find_order, refund], guards=[oq.DenyTools(["refund"])])
        oq.DenyTools(tags=["admin"])
        ```
    """

    name = "deny_tools"

    def __init__(self, names: Iterable[str] = (), *, tags: Iterable[str] = (), reason: str | None = None) -> None:
        self.names = frozenset(names)
        self.tags = frozenset(tags)
        self.reason = reason

        if not self.names and not self.tags:
            raise ValueError("DenyTools needs at least one name or tag.")

    def check(self, request: GuardRequest) -> GuardDecision:
        if _matches(request, self.names, self.tags):
            return GuardDecision.deny(self.reason or f"Tool '{request.tool_name}' is not permitted here.", self.name)

        return GuardDecision.allow(self.name)


class ReadOnly:
    """Deny every tool that declares ``side_effects=True``. For previews, dry runs and untrusted sessions.

    Example:
        ```python
        import orqestra as oq

        preview = oq.Agent("openai:gpt-4o-mini", tools=[find_order, refund], guards=[oq.ReadOnly()])
        ```
    """

    name = "read_only"

    def check(self, request: GuardRequest) -> GuardDecision:
        if request.policy.side_effects:
            return GuardDecision.deny(
                f"Tool '{request.tool_name}' changes things outside the process and this run is read-only.", self.name
            )

        return GuardDecision.allow(self.name)


class CallLimit:
    """Allow at most ``max_calls`` calls per run.

    Counts every call that reaches the guard, once per run, whether or not it later
    succeeds. Retries inside one call are not counted again.

    Args:
        max_calls: The limit.
        tool: Count only this tool (default: all tools together).
        tags: Count only tools carrying one of these tags.
        action: ``"deny"`` (default) or ``"ask"`` once the limit is passed.

    Without a run (``context=None``) calls are counted under one shared bucket.

    Example:
        ```python
        import orqestra as oq

        guards = [
            oq.CallLimit(max_calls=10),                          # all tools together
            oq.CallLimit(max_calls=1, tool="refund", action="ask"),   # a second refund needs a person
        ]
        agent = oq.Agent("openai:gpt-4o-mini", tools=[find_order, refund], guards=guards)
        ```
    """

    name = "call_limit"

    def __init__(
        self,
        max_calls: int,
        *,
        tool: str | None = None,
        tags: Iterable[str] = (),
        action: Literal["deny", "ask"] = "deny",
    ) -> None:
        if max_calls < 0:
            raise ValueError("max_calls cannot be negative.")

        self.max_calls = max_calls
        self.tool = tool
        self.tags = frozenset(tags)
        self.action: Literal["deny", "ask"] = action
        self._counts: dict[str | None, int] = {}
        self._lock = threading.Lock()

    def check(self, request: GuardRequest) -> GuardDecision:
        if self.tool is not None and request.tool_name != self.tool:
            return GuardDecision.allow(self.name)

        if self.tags and not (self.tags & set(request.policy.tags)):
            return GuardDecision.allow(self.name)

        with self._lock:
            used = self._counts.get(request.run_id, 0)

            if used >= self.max_calls:
                scope = f"'{self.tool}'" if self.tool else "tool"
                reason = f"Limit of {self.max_calls} {scope} calls per run reached."

                return GuardDecision(self.action, reason, self.name)

            self._counts[request.run_id] = used + 1

        return GuardDecision.allow(self.name)

    def used(self, run_id: str | None = None) -> int:
        """Calls counted so far for a run."""
        with self._lock:
            return self._counts.get(run_id, 0)

    def reset(self, run_id: str | None = None) -> None:
        """Forget the count for one run, or for all runs when ``run_id`` is omitted."""
        with self._lock:
            if run_id is None:
                self._counts.clear()
            else:
                self._counts.pop(run_id, None)


class ArgumentGuard:
    """Deny a tool call, or ask a person, depending on its arguments.

    When ``when(arguments)`` is true, ``action`` applies to the call; otherwise it passes.

    Example:
        ```python
        import orqestra as oq

        guards = [
            oq.ArgumentGuard("refund", when=lambda a: a["amount_ngn"] > 50000, action="ask", reason="Large refund"),
            oq.ArgumentGuard("send_sms", when=lambda a: not a["to"].startswith("+234"), reason="Nigeria only"),
        ]
        ```

    Args:
        tool: The tool this applies to (other tools pass).
        when: Called with the arguments. Return true to trigger. If it raises, the call is denied.
        action: ``"deny"`` (default) or ``"ask"`` (require human approval).
        reason: Shown to the model (deny) or the approver (ask).
    """

    name = "argument_guard"

    def __init__(
        self,
        tool: str,
        when: Callable[[Mapping[str, Any]], bool],
        *,
        action: Literal["deny", "ask"] = "deny",
        reason: str | None = None,
    ) -> None:
        self.tool = tool
        self.when = when
        self.action: Literal["deny", "ask"] = action
        self.reason = reason

    def check(self, request: GuardRequest) -> GuardDecision:
        if request.tool_name != self.tool:
            return GuardDecision.allow(self.name)

        if self.when(request.arguments):
            reason = self.reason or f"The arguments to '{self.tool}' are not permitted."

            return GuardDecision(self.action, reason, self.name)

        return GuardDecision.allow(self.name)


@dataclass(slots=True)
class FunctionGuard:
    """Wrap a function as a guard. It may return a ``GuardDecision``, ``True`` (allow) or ``False`` (deny).

    >>> FunctionGuard(lambda req: req.tool_name != "danger", name="no_danger")
    """

    fn: Callable[[GuardRequest], GuardDecision | bool | Awaitable[GuardDecision | bool]]
    name: str = "function_guard"
    reason: str = field(default="Refused by a guard.")

    async def check(self, request: GuardRequest) -> GuardDecision:
        outcome = self.fn(request)
        verdict = await outcome if inspect.isawaitable(outcome) else outcome

        if isinstance(verdict, GuardDecision):
            return verdict

        return GuardDecision.allow(self.name) if verdict else GuardDecision.deny(self.reason, self.name)
