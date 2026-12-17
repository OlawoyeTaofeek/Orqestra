"""``ToolExecutor``: runs the tool calls a model asks for, safely.

The agent loop hands it ``ToolCall`` objects and gets ``ToolResult`` objects back
to append to the conversation. Everything between is the executor's job:

1. **Resolve**: unknown tool or unparseable arguments become an error result the
   model can read and repair (with "did you mean ...").
2. **Hooks** (``tool.before``): may change the arguments or answer from a cache.
3. **Guards**: permission policy (deny lists, call limits, argument rules).
4. **Approval**: tools marked ``needs_approval`` (or a guard that says ``ask``)
   wait for a human. No approval handler configured means *denied*, never "run anyway".
5. **Run** with a timeout, retries with backoff, cancellation and deadline checks.
6. **Hooks** (``tool.after`` / ``tool.error``), result truncation, events.

Errors split in two. *Recoverable* ones (bad arguments, a tool that raised, a
timeout, a denial) become ``is_error=True`` results, because the model can often
fix them. *Control* errors (cancellation, budget, deadline, ``ToolFatalError``,
``ToolOutcomeUnknownError``, approval or hook failures) propagate and stop the run.

A tool with ``side_effects=True`` that is not ``idempotent`` is **never retried**,
and if it times out the executor raises ``ToolOutcomeUnknownError`` (it may or may
not have happened), instead of telling the model it failed.

>>> executor = ToolExecutor([get_weather, send_sms], approvals=CliApprovals(), hooks=hooks)
>>> results = await executor.execute_many(response.tool_calls, ctx)
>>> messages = [r.message for r in results]
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from orqestra.core.blocks import ToolCall, ToolResult
from orqestra.core.context import RunContext, ToolCallContext
from orqestra.core.errors import (
    AgentTimeoutError,
    ApprovalError,
    ApprovalExpiredError,
    BudgetExceededError,
    GuardrailViolationError,
    HookError,
    OperationCancelledError,
    OrqestraError,
    ToolArgumentsError,
    ToolError,
    ToolExecutionError,
    ToolFatalError,
    ToolNotFoundError,
    ToolOutcomeUnknownError,
    ToolPermissionDeniedError,
    ToolTimeoutError,
)
from orqestra.core.events import (
    ApprovalRequested,
    ApprovalResolved,
    ErrorInfo,
    GuardrailTriggered,
    ToolCompleted,
    ToolFailed,
    ToolRequested,
    ToolStarted,
    preview,
)
from orqestra.core.hooks import HookManager
from orqestra.core.ids import idempotency_key, new_approval_id
from orqestra.core.protocols import (
    ApprovalDecision,
    ApprovalHandler,
    Tool,
    ToolRegistry,
)
from orqestra.tools.decorator import ToolPolicy
from orqestra.tools.guards import GuardRequest, ToolGuard, evaluate_guards
from orqestra.tools.registry import Toolbox, policy_of

__all__ = ["ToolExecution", "ToolExecutor"]

# Errors that end the run instead of being reported to the model.
_CONTROL_ERRORS = (
    OperationCancelledError,
    BudgetExceededError,
    AgentTimeoutError,
    ApprovalError,
    HookError,
    GuardrailViolationError,
    ToolFatalError,
    ToolOutcomeUnknownError,
)


@dataclass(frozen=True, slots=True)
class ToolExecution:
    """The outcome of one tool call.

    Attributes:
        call: The call as it was executed (arguments may have been changed by a hook or an approver).
        result: What to give the model.
        duration_ms: Time spent running the tool (0 when it never ran).
        attempts: How many times the tool was started.
        cached: A ``tool.before`` hook answered, so the tool did not run.
        error: The exception behind an error result, if any.
        approval: The human's decision, if one was needed.
    """

    call: ToolCall
    result: ToolResult
    duration_ms: float = 0.0
    attempts: int = 0
    cached: bool = False
    error: BaseException | None = None
    approval: ApprovalDecision | None = None

    @property
    def is_error(self) -> bool:
        return self.result.is_error

    @property
    def message(self) -> Any:
        """The ``ToolMessage`` to append to the conversation."""
        return self.result.to_message(name=self.call.name)


class ToolExecutor:
    """Runs tool calls. See the module docstring for the pipeline.

    Args:
        tools: A ``Toolbox``, any ``ToolRegistry``, or an iterable of tools/functions.
        hooks: ``HookManager`` for ``tool.before`` / ``tool.after`` / ``tool.error``.
        guards: Permission guards (see ``orqestra.tools.guards``).
        approvals: Gets a human decision. Without one, any call needing approval is denied.
        default_timeout: Seconds a tool may run when its policy sets none (``None``: no limit).
        default_max_result_chars: Longest result sent to the model when the policy sets none.
        max_parallel: How many tool calls of one step may run at once.
        max_retry_delay: Cap for the retry backoff, in seconds.
        backoff: Multiplier applied to the retry delay after each failed attempt.
    """

    def __init__(
        self,
        tools: Toolbox | ToolRegistry | Iterable[Any],
        *,
        hooks: HookManager | None = None,
        guards: Iterable[ToolGuard] = (),
        approvals: ApprovalHandler | None = None,
        default_timeout: float | None = 60.0,
        default_max_result_chars: int | None = 20_000,
        max_parallel: int = 8,
        max_retry_delay: float = 30.0,
        backoff: float = 2.0,
    ) -> None:
        if max_parallel < 1:
            raise ValueError("max_parallel must be at least 1.")

        if default_timeout is not None and default_timeout <= 0:
            raise ValueError("default_timeout must be positive.")

        if backoff < 1:
            raise ValueError("backoff must be at least 1.")

        self.tools: Toolbox | ToolRegistry = (
            tools if isinstance(tools, (Toolbox, ToolRegistry)) else Toolbox(*tools)
        )
        self.hooks = hooks
        self.guards: list[ToolGuard] = list(guards)
        self.approvals = approvals
        self.default_timeout = default_timeout
        self.default_max_result_chars = default_max_result_chars
        self.max_parallel = max_parallel
        self.max_retry_delay = max_retry_delay
        self.backoff = backoff

    # ================================================================ public
    def specs(self) -> list[Any]:
        """The tool specs to offer the model."""
        return list(self.tools.specs())

    async def execute(
        self, call: ToolCall, context: RunContext | None = None, *, occurrence: int = 0
    ) -> ToolExecution:
        """Run one tool call and return its outcome.

        Args:
            call: What the model asked for.
            context: The run. Without one, a throwaway context is used (no events are observed).
            occurrence: Distinguishes identical calls in one step (for the idempotency key).

        Raises:
            OperationCancelledError, AgentTimeoutError, BudgetExceededError: The run must stop.
            ToolFatalError: A tool declared the failure unrecoverable.
            ToolOutcomeUnknownError: A side-effecting tool timed out; it may have run.
            ApprovalError, HookError, GuardrailViolationError: See the module docstring.
        """
        ctx = context if context is not None else RunContext()

        with ctx.activate():
            return await self._execute(call, ctx, occurrence)

    async def execute_many(self, calls: Sequence[ToolCall], context: RunContext | None = None) -> list[ToolExecution]:
        """Run the calls of one model turn; results come back in the same order.

        Consecutive ``parallel_safe`` calls run concurrently (at most ``max_parallel``
        at once). A call whose tool is not ``parallel_safe`` runs alone, after the
        calls before it and before the calls after it.
        """
        ctx = context if context is not None else RunContext()
        seen: dict[str, int] = {}
        jobs: list[tuple[ToolCall, int, bool]] = []

        for call in calls:
            key = f"{call.name}:{_canonical(call.arguments)}"
            occurrence = seen.get(key, 0)
            seen[key] = occurrence + 1
            tool = self.tools.get(call.name)
            jobs.append((call, occurrence, tool is None or policy_of(tool).parallel_safe))

        results: list[ToolExecution | None] = [None] * len(jobs)
        semaphore = asyncio.Semaphore(self.max_parallel)

        async def run(index: int) -> None:
            call, occurrence, _ = jobs[index]

            async with semaphore:
                results[index] = await self.execute(call, ctx, occurrence=occurrence)

        batch: list[int] = []

        for index, (_, _, parallel) in enumerate(jobs):
            if parallel:
                batch.append(index)
                continue

            await _gather(run(i) for i in batch)
            batch = []
            await run(index)

        await _gather(run(i) for i in batch)

        return [r for r in results if r is not None]

    # ============================================================== pipeline
    async def _execute(self, call: ToolCall, ctx: RunContext, occurrence: int) -> ToolExecution:
        key = idempotency_key(ctx.run_id, call.name, call.arguments, step=ctx.step, occurrence=occurrence)
        ctx.emit(
            ToolRequested(
                call_id=call.id,
                tool_name=call.name,
                arguments=dict(call.arguments),
                idempotency_key=key,
                arguments_valid=call.arguments_valid,
            )
        )
        ctx.check()

        # 1. Resolve --------------------------------------------------------
        tool = self.tools.get(call.name)

        if tool is None:
            hint = _did_you_mean(self.tools, call.name)
            error: ToolError = ToolNotFoundError(f"There is no tool named '{call.name}'.{hint}", tool_name=call.name)

            return self._rejected(ctx, call, error)

        if not call.arguments_valid:
            error = ToolArgumentsError(
                f"The arguments for '{call.name}' were not valid JSON: {call.parse_error}. Send the call again with valid JSON.",
                tool_name=call.name,
            )

            return self._rejected(ctx, call, error)

        policy = policy_of(tool)
        started = ctx.clock.monotonic()

        # 2. tool.before hooks ---------------------------------------------
        if self.hooks is not None:
            before = await self.hooks.tool_before(call, ctx)
            call = before.call

            if before.short_circuited:
                return await self._answered(ctx, call, before.result, before.is_error, policy_started=started)

        # 3. Guards ----------------------------------------------------------
        force_approval: str | None = None

        if self.guards:
            verdict = await evaluate_guards(self.guards, GuardRequest(call, tool, policy, ctx))

            if verdict.action == "deny":
                ctx.emit(GuardrailTriggered(guardrail=verdict.guard or "tool_guard", stage="tool_input", action="block", detail=verdict.reason))
                error = ToolPermissionDeniedError(verdict.reason or "This call is not permitted.", tool_name=call.name)

                return self._rejected(ctx, call, error)

            if verdict.action == "ask":
                ctx.emit(GuardrailTriggered(guardrail=verdict.guard or "tool_guard", stage="tool_input", action="warn", detail=verdict.reason))
                force_approval = verdict.reason or "A guard requires approval."

        # 4. Approval -------------------------------------------------------
        decision: ApprovalDecision | None = None

        if force_approval is not None or policy.requires_approval(call.arguments):
            outcome = await self._approve(ctx, call, force_approval)

            if isinstance(outcome, ToolExecution):
                return outcome

            decision = outcome
            call = _apply_decision(call, decision)

        # 5. Run -----------------------------------------------------------
        tool_ctx = ctx.tool_context(call, attempt=1, occurrence=occurrence)

        return await self._run(ctx, call, tool, tool_ctx, decision, started)

    # ------------------------------------------------------------- approval
    async def _approve(
        self, ctx: RunContext, call: ToolCall, reason: str | None
    ) -> ApprovalDecision | ToolExecution:
        approval_id = new_approval_id()
        request = ApprovalRequested(
            approval_id=approval_id,
            call_id=call.id,
            tool_name=call.name,
            arguments=dict(call.arguments),
            reason=reason or f"'{call.name}' requires approval.",
        )

        if self.approvals is None:
            ctx.emit(request)
            ctx.emit(ApprovalResolved(approval_id=approval_id, decision="rejected", decided_by="orqestra", reason="No approval handler is configured."))
            error = ToolPermissionDeniedError(
                f"'{call.name}' needs a human's approval and none is available, so it was not run.", tool_name=call.name
            )

            return self._rejected(ctx, call, error)

        ctx.emit(request)

        try:
            decision = await self.approvals.request(request)
        except ApprovalExpiredError:
            ctx.emit(ApprovalResolved(approval_id=approval_id, decision="expired", decided_by="orqestra", reason="Timed out."))
            error = ToolPermissionDeniedError(f"Approval for '{call.name}' expired, so it was not run.", tool_name=call.name)

            return self._rejected(ctx, call, error)

        ctx.emit(
            ApprovalResolved(
                approval_id=approval_id, decision=decision.decision, decided_by=decision.decided_by, reason=decision.reason
            )
        )

        if decision.decision == "rejected":
            why = f" Reason: {decision.reason}" if decision.reason else ""
            error = ToolPermissionDeniedError(f"A human declined to run '{call.name}'.{why}", tool_name=call.name)

            return self._rejected(ctx, call, error, approval=decision)

        return decision

    # ------------------------------------------------------------------ run
    async def _run(
        self,
        ctx: RunContext,
        call: ToolCall,
        tool: Tool,
        tool_ctx: ToolCallContext,
        approval: ApprovalDecision | None,
        started: float,
    ) -> ToolExecution:
        policy = policy_of(tool)
        max_attempts = 1 + policy.retries
        delay = policy.retry_delay
        attempt = 0

        while True:
            attempt += 1

            if attempt > 1:  # the first attempt was checked on entry; this call's own budget use must not block its retries
                ctx.cancel.raise_if_cancelled()

                if ctx.expired:
                    ctx.check()

            ctx.emit(ToolStarted(call_id=call.id, tool_name=call.name, attempt=attempt))
            attempt_started = ctx.clock.monotonic()

            try:
                value = await self._invoke(ctx, tool, call, ToolCallContext(ctx, call, tool_ctx.idempotency_key, attempt), policy.timeout)
            except _CONTROL_ERRORS as exc:
                ctx.emit(ToolFailed(call_id=call.id, tool_name=call.name, error=ErrorInfo.from_exception(exc), attempt=attempt, will_retry=False, duration_ms=_ms(ctx, attempt_started)))

                raise
            except Exception as exc:  # noqa: BLE001 - every tool failure is classified by _as_tool_error
                error = _as_tool_error(exc, call.name)
                elapsed = _ms(ctx, attempt_started)

                if isinstance(error, ToolTimeoutError) and not policy.safe_to_retry:
                    unknown = ToolOutcomeUnknownError(tool_name=call.name, tool_call_id=call.id, run_id=ctx.run_id, raw_error=error)
                    ctx.emit(ToolFailed(call_id=call.id, tool_name=call.name, error=ErrorInfo.from_exception(unknown), attempt=attempt, will_retry=False, duration_ms=elapsed))

                    raise unknown from error

                will_retry = error.retryable and policy.safe_to_retry and attempt < max_attempts
                ctx.emit(ToolFailed(call_id=call.id, tool_name=call.name, error=ErrorInfo.from_exception(error), attempt=attempt, will_retry=will_retry, duration_ms=elapsed))

                if will_retry:
                    await ctx.clock.sleep(min(delay, self.max_retry_delay))
                    delay *= self.backoff
                    continue

                return await self._failed(ctx, call, error, attempt, approval, started)

            return await self._succeeded(ctx, call, policy, value, attempt, approval, started)

    async def _invoke(
        self, ctx: RunContext, tool: Tool, call: ToolCall, tool_ctx: ToolCallContext, policy_timeout: float | None
    ) -> Any:
        """Call ``tool.invoke`` with the effective timeout, stopping early on cancellation."""
        timeout = policy_timeout if policy_timeout is not None else self.default_timeout
        remaining = ctx.remaining_seconds()

        if remaining is not None:
            timeout = remaining if timeout is None else min(timeout, remaining)

        work = asyncio.ensure_future(tool.invoke(call.arguments, tool_ctx))
        cancelled = asyncio.ensure_future(ctx.cancel.wait())

        try:
            done, _ = await asyncio.wait({work, cancelled}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            work.cancel()
            cancelled.cancel()

            raise
        finally:
            if not cancelled.done():
                cancelled.cancel()

        if work in done:
            return work.result()

        work.cancel()

        with contextlib.suppress(asyncio.CancelledError, Exception):
            await work

        if cancelled in done:
            ctx.cancel.raise_if_cancelled()

        ctx.check()  # the run's own deadline expired: AgentTimeoutError

        raise ToolTimeoutError(
            f"Tool '{call.name}' timed out after {timeout:g} seconds.", tool_name=call.name, timeout=timeout
        )

    # -------------------------------------------------------------- results
    async def _succeeded(
        self,
        ctx: RunContext,
        call: ToolCall,
        policy: ToolPolicy,
        value: Any,
        attempts: int,
        approval: ApprovalDecision | None,
        started: float,
    ) -> ToolExecution:
        is_error = False

        if self.hooks is not None:
            after = await self.hooks.tool_after(call, value, False, ctx)
            value, is_error = after.result, after.is_error

        limit = policy.max_result_chars if policy.max_result_chars is not None else self.default_max_result_chars
        result = ToolResult.from_value(call.id, value, max_chars=limit, is_error=is_error)
        duration = _ms(ctx, started)
        ctx.emit(ToolCompleted(call_id=call.id, tool_name=call.name, result_preview=_preview(result), is_error=is_error, duration_ms=duration))

        return ToolExecution(call, result, duration, attempts, False, None, approval)

    async def _failed(
        self,
        ctx: RunContext,
        call: ToolCall,
        error: ToolError,
        attempts: int,
        approval: ApprovalDecision | None,
        started: float,
    ) -> ToolExecution:
        if self.hooks is not None:
            recovery = await self.hooks.tool_error(call, error, ctx)

            if recovery is not None:
                result = ToolResult.from_value(call.id, recovery.result, max_chars=self.default_max_result_chars, is_error=recovery.is_error)
                duration = _ms(ctx, started)
                ctx.emit(ToolCompleted(call_id=call.id, tool_name=call.name, result_preview=_preview(result), is_error=recovery.is_error, duration_ms=duration))

                return ToolExecution(call, result, duration, attempts, False, None, approval)

        result = _error_result(call, error)
        duration = _ms(ctx, started)
        ctx.emit(ToolCompleted(call_id=call.id, tool_name=call.name, result_preview=_preview(result), is_error=True, duration_ms=duration))

        return ToolExecution(call, result, duration, attempts, False, error, approval)

    async def _answered(
        self, ctx: RunContext, call: ToolCall, value: Any, is_error: bool, *, policy_started: float
    ) -> ToolExecution:
        """A ``tool.before`` hook supplied the result; the tool did not run."""
        result = ToolResult.from_value(call.id, value, max_chars=self.default_max_result_chars, is_error=is_error)
        duration = _ms(ctx, policy_started)
        ctx.emit(ToolCompleted(call_id=call.id, tool_name=call.name, result_preview=_preview(result), is_error=is_error, duration_ms=duration, cached=True))

        return ToolExecution(call, result, duration, 0, True)

    def _rejected(
        self, ctx: RunContext, call: ToolCall, error: ToolError, *, approval: ApprovalDecision | None = None
    ) -> ToolExecution:
        """The call never reached the tool: unknown, malformed, denied or declined."""
        result = _error_result(call, error)
        ctx.emit(ToolCompleted(call_id=call.id, tool_name=call.name, result_preview=_preview(result), is_error=True, duration_ms=0.0))

        return ToolExecution(call, result, 0.0, 0, False, error, approval)


# ============================================================================
# HELPERS
# ============================================================================


def _apply_decision(call: ToolCall, decision: ApprovalDecision) -> ToolCall:
    """The call to run after approval: with the approver's arguments when they changed them."""
    if decision.decision == "modified" and decision.arguments is not None:
        return call.evolve(arguments=dict(decision.arguments))

    return call


def _as_tool_error(exc: Exception, tool_name: str) -> ToolError:
    if isinstance(exc, ToolError):
        if not exc.tool_name:
            exc.tool_name = tool_name

        return exc

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return ToolTimeoutError(f"Tool '{tool_name}' timed out.", tool_name=tool_name, raw_error=exc)

    if isinstance(exc, OrqestraError):  # a non-tool Orqestra error raised inside a tool (e.g. an MCP failure)
        return ToolExecutionError(f"Tool '{tool_name}' failed: {exc}", tool_name=tool_name, raw_error=exc)

    return ToolExecutionError(f"Tool '{tool_name}' failed: {type(exc).__name__}: {exc}", tool_name=tool_name, raw_error=exc)


def _error_result(call: ToolCall, error: ToolError) -> ToolResult:
    return ToolResult.error(
        call.id,
        str(error),
        metadata={"error": error.code, "retryable": bool(getattr(error, "retryable", False))},
    )


def _did_you_mean(tools: Toolbox | ToolRegistry, name: str) -> str:
    import difflib

    close = difflib.get_close_matches(name, tools.names(), n=3, cutoff=0.5)

    if close:
        return " Did you mean " + " or ".join(f"'{n}'" for n in close) + "?"

    available = tools.names()

    return f" Available tools: {', '.join(available)}." if available else " No tools are available."


def _preview(result: ToolResult) -> str | None:
    content = result.content

    return preview(content if isinstance(content, str) else [getattr(p, "type", "part") for p in content])


def _ms(ctx: RunContext, since: float) -> float:
    return max(0.0, (ctx.clock.monotonic() - since) * 1000.0)


def _canonical(arguments: Mapping[str, Any]) -> str:
    try:
        return json.dumps(arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr(sorted(arguments.items(), key=lambda kv: kv[0]))


async def _gather(coroutines: Iterable[Any]) -> None:
    """Run coroutines together; if one raises, cancel the rest and re-raise."""
    tasks = [asyncio.ensure_future(c) for c in coroutines]

    if not tasks:
        return

    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()

        await asyncio.gather(*tasks, return_exceptions=True)

        raise