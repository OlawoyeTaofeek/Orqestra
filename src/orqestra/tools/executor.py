# src/orqestra/tools/executor.py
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

Side-effecting tools (``side_effects=True``: payments, messages, writes) run
under stricter rules, so an action never happens twice:

* The call is **claimed** in the ``IdempotencyStore`` under its idempotency key
  before it runs. A key that already completed gives back its first result without
  running; a key another run is working on is refused.
* It is **not retried** unless it is also ``idempotent``.
* A failure is reported to the model only when it is **certain** the action did not
  happen (see ``orqestra.tools.effects.certainly_not_done``). Otherwise the tool's
  ``check`` function is asked; ``done`` gives its result, ``not_done`` allows one more
  run with the same key, and ``unknown`` (or no check) raises
  ``ToolOutcomeUnknownError`` instead of telling the model it failed.
* Each completed action is recorded on the run (``RunContext.side_effects``), and
  ``undo(ctx)`` reverses them, newest first, with each tool's ``undo`` function.

>>> executor = ToolExecutor([get_weather, send_sms], approvals=CliApprovals(), hooks=hooks)
>>> results = await executor.execute_many(response.tool_calls, ctx)
>>> messages = [r.message for r in results]
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from orqestra.core.blocks import ToolCall, ToolResult
from orqestra.core.context import RunContext, SideEffect, ToolCallContext, current_run_context
from orqestra.core.errors import (
    AgentTimeoutError,
    ApprovalError,
    ApprovalDeferred,
    ApprovalExpiredError,
    BudgetExceededError,
    CompensationError,
    GuardrailViolationError,
    HookError,
    OperationCancelledError,
    ToolArgumentsError,
    ToolError,
    ToolFatalError,
    ToolNotFoundError,
    ToolDefinitionError,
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
    ToolOutcomeChecked,
    ToolRequested,
    ToolStarted,
    ToolUndone,
    preview,
)
from orqestra.core.hooks import HookManager
from orqestra.core.ids import idempotency_key, new_approval_id
from orqestra.core.protocols import (
    ApprovalDecision,
    ApprovalHandler,
    IdempotencyRecord,
    IdempotencyStore,
    Tool,
    ToolRegistry,
)
from orqestra.core.stores import call_store, default_idempotency_store
from orqestra.tools.decorator import ToolPolicy, failure_from_exception
from orqestra.tools.effects import Outcome, call_user_function, certainly_not_done
from orqestra.tools.guards import GuardRequest, ToolGuard, evaluate_guards
from orqestra.tools.output import ToolOutput
from orqestra.tools.registry import Toolbox, policy_of

__all__ = ["ToolExecution", "ToolExecutor", "UndoReport"]

logger = logging.getLogger("orqestra.tools")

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
        ends_run: The tool declares ``ends_run`` and succeeded, so the run ends with this result.
        deferred: The call waits for a human's decision (the run pauses); it did not run.
    """

    call: ToolCall
    result: ToolResult
    duration_ms: float = 0.0
    attempts: int = 0
    cached: bool = False
    error: BaseException | None = None
    approval: ApprovalDecision | None = None
    ends_run: bool = False
    deferred: ApprovalRequested | None = None

    @property
    def is_error(self) -> bool:
        return self.result.is_error

    @property
    def message(self) -> Any:
        """The ``ToolMessage`` to append to the conversation."""
        return self.result.to_message(name=self.call.name)


@dataclass(frozen=True, slots=True)
class UndoReport:
    """What ``ToolExecutor.undo`` did.

    Attributes:
        undone: Side effects reversed, newest first.
        skipped: Side effects whose tool has no ``undo`` function (they stand).
        failed: Side effects whose undo raised, with the error (``undo`` raises ``CompensationError`` then).
    """

    undone: tuple[SideEffect, ...] = ()
    skipped: tuple[SideEffect, ...] = ()
    failed: tuple[tuple[SideEffect, BaseException], ...] = ()

    @property
    def ok(self) -> bool:
        return not self.failed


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
        idempotency: Where side-effecting calls are claimed and their results kept (``IdempotencyStore``).
            In memory by default; pass ``orqestra.stores.SQLiteIdempotencyStore`` so a restarted process,
            or another worker, never repeats an action.
        claim_lease: Seconds during which another run's unfinished claim counts as "still running" (refused);
            after that it counts as cut off by a crash, and the tool's ``check`` decides.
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
        idempotency: IdempotencyStore | None = None,
        claim_lease: float = 300.0,
        defer_approvals: bool = False,
    ) -> None:
        if max_parallel < 1:
            raise ValueError("max_parallel must be at least 1.")

        if default_timeout is not None and default_timeout <= 0:
            raise ValueError("default_timeout must be positive.")

        if backoff < 1:
            raise ValueError("backoff must be at least 1.")

        if claim_lease < 0:
            raise ValueError("claim_lease cannot be negative.")

        self.tools: Toolbox | ToolRegistry = (
            tools if isinstance(tools, (Toolbox, ToolRegistry)) else Toolbox(*tools)
        )
        self.hooks = hooks
        self.guards: list[ToolGuard] = list(guards)
        self.approvals = approvals
        self.defer_approvals = defer_approvals  # with no handler (or one raising ApprovalDeferred), pause instead of refusing
        self.default_timeout = default_timeout
        self.default_max_result_chars = default_max_result_chars
        self.max_parallel = max_parallel
        self.max_retry_delay = max_retry_delay
        self.backoff = backoff
        self.idempotency: IdempotencyStore = idempotency if idempotency is not None else default_idempotency_store()
        self.claim_lease = claim_lease

    # ================================================================ public
    def specs(self) -> list[Any]:
        """The tool specs to offer the model."""
        return list(self.tools.specs())

    async def execute(
        self,
        call: ToolCall,
        context: RunContext | None = None,
        *,
        occurrence: int = 0,
        decision: ApprovalDecision | None = None,
        approval_id: str | None = None,
    ) -> ToolExecution:
        """Run one tool call and return its outcome.

        Args:
            call: What the model asked for.
            context: The run. Without one, a throwaway context is used (no events are observed).
            occurrence: Distinguishes identical calls in one step (for the idempotency key).
            decision: A human's decision already made for this call (a paused run being resumed); it is used
                instead of asking again. ``approval_id`` is the request it answers.

        Raises:
            OperationCancelledError, AgentTimeoutError, BudgetExceededError: The run must stop.
            ToolFatalError: A tool declared the failure unrecoverable.
            ToolOutcomeUnknownError: A side-effecting tool may or may not have acted, and its check could not tell.
            ApprovalError, HookError, GuardrailViolationError: See the module docstring.
        """
        # Each call is its own span (a child of the step), so its events, and any agent the tool runs, sit under it.
        ctx = (context if context is not None else RunContext()).child()

        with ctx.activate():
            return await self._execute(call, ctx, occurrence, decided=decision, approval_id=approval_id)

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
    async def _execute(
        self, call: ToolCall, ctx: RunContext, occurrence: int, *, decided: ApprovalDecision | None = None, approval_id: str | None = None
    ) -> ToolExecution:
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
        await ctx.acheck()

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
        asks = decided is not None or force_approval is not None or policy.requires_approval(call.arguments)

        if asks and (invalid := _invalid_arguments(tool, call)) is not None:  # never ask a person about a call that cannot run
            return self._rejected(ctx, call, invalid)

        if decided is not None:  # decided while the run was paused
            ctx.emit(ApprovalResolved(approval_id=approval_id or "", decision=decided.decision, decided_by=decided.decided_by, reason=decided.reason))

            if decided.decision == "rejected":
                why = f" Reason: {decided.reason}" if decided.reason else ""
                error = ToolPermissionDeniedError(f"A human declined to run '{call.name}'.{why}", tool_name=call.name)

                return self._rejected(ctx, call, error, approval=decided)

            decision = decided
            call = _apply_decision(call, decision)
        elif force_approval is not None or policy.requires_approval(call.arguments):
            outcome = await self._approve(ctx, call, force_approval)

            if isinstance(outcome, ToolExecution):
                return outcome

            decision = outcome
            call = _apply_decision(call, decision)

        if decision is not None and decision.decision == "modified" and (invalid := _invalid_arguments(tool, call)) is not None:
            return self._rejected(ctx, call, invalid, approval=decision)  # the person's change is checked like the model's

        # 5. Run -----------------------------------------------------------
        await ctx.acount_tool_call()
        tool_ctx = ctx.tool_context(call, attempt=1, occurrence=occurrence, key=_business_key(policy, call), counted=True)

        if policy.side_effects:
            return await self._run_side_effect(ctx, call, tool, tool_ctx, decision, started)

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

        if self.approvals is None and self.defer_approvals:
            ctx.emit(request)

            return self._deferred(call, request)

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
        except ApprovalDeferred:
            if not self.defer_approvals:
                ctx.emit(ApprovalResolved(approval_id=approval_id, decision="rejected", decided_by="orqestra", reason="Deferred, but this run cannot pause."))
                error = ToolPermissionDeniedError(
                    f"Approval for '{call.name}' was deferred, but this run cannot pause (give the agent a checkpointer), so it was not run.",
                    tool_name=call.name,
                )

                return self._rejected(ctx, call, error)

            return self._deferred(call, request)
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
    async def _attempts(
        self, ctx: RunContext, call: ToolCall, tool: Tool, tool_ctx: ToolCallContext
    ) -> tuple[Any, ToolError | None, BaseException | None, int]:
        """Run the tool, retrying what may be retried.

        Returns ``(value, None, None, attempts)`` on success, else ``(None, error, raised, attempts)`` where
        ``raised`` is the exception the tool raised. Control errors propagate.
        """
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
            except Exception as exc:
                error = _as_tool_error(exc, call.name)
                will_retry = error.retryable and policy.safe_to_retry and attempt < max_attempts
                ctx.emit(ToolFailed(call_id=call.id, tool_name=call.name, error=ErrorInfo.from_exception(error), attempt=attempt, will_retry=will_retry, duration_ms=_ms(ctx, attempt_started)))

                if will_retry:
                    await ctx.clock.sleep(min(delay, self.max_retry_delay))
                    delay *= self.backoff
                    continue

                return None, error, exc, attempt

            return value, None, None, attempt

    async def _run(
        self,
        ctx: RunContext,
        call: ToolCall,
        tool: Tool,
        tool_ctx: ToolCallContext,
        approval: ApprovalDecision | None,
        started: float,
    ) -> ToolExecution:
        """A tool without side effects: a failure is reported to the model, which may try again."""
        value, error, _, attempts = await self._attempts(ctx, call, tool, tool_ctx)

        if error is not None:
            return await self._failed(ctx, call, error, attempts, approval, started)

        return await self._succeeded(ctx, call, policy_of(tool), value, attempts, approval, started)

    # ---------------------------------------------------------- side effects
    async def _run_side_effect(
        self,
        ctx: RunContext,
        call: ToolCall,
        tool: Tool,
        tool_ctx: ToolCallContext,
        approval: ApprovalDecision | None,
        started: float,
    ) -> ToolExecution:
        """A tool that changes the world: claimed in the store first, never repeated, checked when in doubt."""
        policy = policy_of(tool)
        key = tool_ctx.idempotency_key

        if getattr(self.idempotency, "_implicit", False):
            _warn_in_memory(call.name)

        effect = SideEffect(tool_name=call.name, arguments=dict(call.arguments), idempotency_key=key, call_id=call.id, run_id=ctx.run_id)
        existing = await call_store(self.idempotency, self.idempotency.claim, key, tool_name=call.name, arguments=call.arguments, run_id=ctx.run_id)

        if existing is not None and existing.status == "started" and existing.run_id == ctx.run_id:
            # the same action asked for twice in this run (two identical calls at once): wait for the first one
            existing = await self._await_claim(ctx, key, policy)

            if existing is None:  # the first one certainly failed and gave the key back: this call may try
                existing = await call_store(self.idempotency, self.idempotency.claim, key, tool_name=call.name, arguments=call.arguments, run_id=ctx.run_id)

        if existing is not None:
            if existing.status == "completed":
                # given back, not done again; it is not this call's side effect, so this run never undoes it
                ctx.emit(ToolOutcomeChecked(call_id=call.id, tool_name=call.name, idempotency_key=key, outcome="done", source="store", reason="It already happened; its first result is given back and it does not run again."))
                stored = _stored_result(existing.result, call)

                return await self._succeeded(ctx, call, policy, stored.content, 0, approval, started, cached=True, is_error=stored.is_error)

            age = (datetime.now(UTC) - existing.started_at).total_seconds()

            if age < self.claim_lease:
                raise self._unknown(ctx, call, key, f"the same action is already in progress (run {existing.run_id}, claimed {age:.0f} seconds ago)")

            outcome = await self._check(ctx, call, policy, effect, f"an earlier attempt (run {existing.run_id}) started it and never recorded how it ended")

            if outcome.status == "done":
                return await self._done(ctx, call, policy, effect, outcome.result, 0, approval, started)

            if outcome.status == "unknown":
                raise self._unknown(ctx, call, key, outcome.reason)

            if await call_store(self.idempotency, self.idempotency.take_over, key, token=existing.token, run_id=ctx.run_id) is None:
                raise self._unknown(ctx, call, key, "another run took the same action over at the same moment")

        for round_number in (1, 2):  # a second round only after the check said the first did not act
            value, error, raised, attempts = await self._attempts(ctx, call, tool, tool_ctx)

            if error is None:
                return await self._done(ctx, call, policy, effect, value, attempts, approval, started)

            if raised is not None and certainly_not_done(raised):
                await call_store(self.idempotency, self.idempotency.release, key)

                return await self._failed(ctx, call, error, attempts, approval, started)

            outcome = await self._check(ctx, call, policy, effect, f"it failed in a way that does not show whether it acted ({error})")

            if outcome.status == "done":
                return await self._done(ctx, call, policy, effect, outcome.result, attempts, approval, started)

            if outcome.status == "unknown":
                raise self._unknown(ctx, call, key, outcome.reason, raw=error)

            if round_number == 2:  # the check says it did not act: a plain failure the model may hear about
                await call_store(self.idempotency, self.idempotency.release, key)

                return await self._failed(ctx, call, error, attempts, approval, started)

        raise AssertionError("unreachable")  # pragma: no cover

    async def _await_claim(self, ctx: RunContext, key: str, policy: ToolPolicy) -> IdempotencyRecord | None:
        """Wait (up to the tool's timeout) for a claim held by this run to finish; the record then, or ``None`` if released."""
        limit = policy.timeout if policy.timeout is not None else (self.default_timeout or 60.0)
        deadline = asyncio.get_running_loop().time() + limit
        record = await call_store(self.idempotency, self.idempotency.get, key)

        while record is not None and record.status == "started" and asyncio.get_running_loop().time() < deadline:
            ctx.cancel.raise_if_cancelled()
            await asyncio.sleep(0.01)
            record = await call_store(self.idempotency, self.idempotency.get, key)

        return record

    async def _done(
        self,
        ctx: RunContext,
        call: ToolCall,
        policy: ToolPolicy,
        effect: SideEffect,
        value: Any,
        attempts: int,
        approval: ApprovalDecision | None,
        started: float,
    ) -> ToolExecution:
        """The action happened: record it in the store first (a crash after this replays it), then on the run."""
        await call_store(self.idempotency, self.idempotency.complete, effect.idempotency_key, ToolResult.from_value(call.id, value).model_dump(mode="json"))
        ctx.record_side_effect(replace(effect, result=value))

        return await self._succeeded(ctx, call, policy, value, attempts, approval, started)

    async def _check(self, ctx: RunContext, call: ToolCall, policy: ToolPolicy, effect: SideEffect, why: str) -> Outcome:
        """Ask the tool's ``check`` function whether the action happened. Never raises: a failing check is ``unknown``."""
        if policy.check is None:
            found = Outcome.unknown(f"{why}, and '{call.name}' has no check function to find out")
        else:
            timeout = policy.timeout if policy.timeout is not None else self.default_timeout

            try:
                answer = await call_user_function(policy.check, effect, timeout=timeout)
            except _CONTROL_ERRORS:
                raise
            except Exception as exc:
                found = Outcome.unknown(f"{why}, and its check failed: {type(exc).__name__}: {exc}")
            else:
                found = answer if isinstance(answer, Outcome) else Outcome.unknown(
                    f"{why}, and its check returned {type(answer).__name__} instead of an Outcome"
                )

        ctx.emit(ToolOutcomeChecked(call_id=call.id, tool_name=call.name, idempotency_key=effect.idempotency_key, outcome=found.status, source="check", reason=found.reason or why))

        return found

    @staticmethod
    def _unknown(ctx: RunContext, call: ToolCall, key: str, reason: str | None, *, raw: BaseException | None = None) -> ToolOutcomeUnknownError:
        text = (
            f"The outcome of '{call.name}' is unknown: {reason or 'it may or may not have acted'}. It will not run again "
            f"automatically. Look it up with idempotency key {key!r}, then record the answer in the executor's idempotency "
            "store: complete(key, result) if it happened, release(key) if it did not."
        )
        error = ToolOutcomeUnknownError(text, tool_name=call.name, tool_call_id=call.id, run_id=ctx.run_id, idempotency_key=key, raw_error=raw)
        ctx.emit(ToolFailed(call_id=call.id, tool_name=call.name, error=ErrorInfo.from_exception(error), attempt=1, will_retry=False))

        return error

    # ------------------------------------------------------------------ undo
    async def undo(self, context: RunContext | None = None) -> UndoReport:
        """Reverse the run's completed side effects, newest first, with each tool's ``undo`` function.

        Only actions this run performed are reversed: a result given back from the idempotency store (the action
        was done by an earlier call or run) is not this run's to undo. Each undo gets the ``SideEffect`` (send ``effect.undo_key`` to the other system, so the reverse
        action also happens once). An effect whose tool has no ``undo`` is left alone and reported as skipped.

        Raises:
            CompensationError: An undo failed. ``.completed`` lists the keys undone, ``.pending`` the ones a
                person must still reverse. Never ignore it: some effects stand and others were reversed.
        """
        ctx = context if context is not None else current_run_context()

        if ctx is None:
            raise ValueError("undo() needs the run whose side effects to reverse: pass context=.")

        undone: list[SideEffect] = []
        skipped: list[SideEffect] = []
        failed: list[tuple[SideEffect, BaseException]] = []

        for effect in reversed(ctx.side_effects):
            tool = self.tools.get(effect.tool_name)
            policy = policy_of(tool) if tool is not None else None

            if policy is None or policy.undo is None:
                skipped.append(effect)
                continue

            timeout = policy.timeout if policy.timeout is not None else self.default_timeout

            try:
                await call_user_function(policy.undo, effect, timeout=timeout)
            except Exception as exc:
                failed.append((effect, exc))
                ctx.emit(ToolUndone(call_id=effect.call_id, tool_name=effect.tool_name, idempotency_key=effect.idempotency_key, ok=False, error=ErrorInfo.from_exception(exc)))
                continue

            ctx.forget_side_effect(effect)
            undone.append(effect)
            ctx.emit(ToolUndone(call_id=effect.call_id, tool_name=effect.tool_name, idempotency_key=effect.idempotency_key))

        report = UndoReport(tuple(undone), tuple(skipped), tuple(failed))

        if failed:
            lines = "; ".join(f"{e.tool_name} {dict(e.arguments)} (key {e.idempotency_key}): {type(x).__name__}: {x}" for e, x in failed)

            raise CompensationError(
                f"{len(failed)} side effect(s) could not be undone and need a person: {lines}",
                completed=[e.idempotency_key for e in undone],
                pending=[e.idempotency_key for e, _ in failed],
                raw_error=failed[0][1],
            )

        return report

    async def _invoke(
        self, ctx: RunContext, tool: Tool, call: ToolCall, tool_ctx: ToolCallContext, policy_timeout: float | None
    ) -> Any:
        """Call ``tool.invoke`` with the effective timeout, stopping early on cancellation."""
        timeout = policy_timeout if policy_timeout is not None else self.default_timeout
        remaining = ctx.remaining_seconds()

        own = timeout

        if remaining is not None:
            timeout = remaining if timeout is None else min(timeout, remaining)

        run_limited = remaining is not None and (own is None or remaining <= own)  # the run's deadline sets the wait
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

        if run_limited:  # the wait can end a few ms before the clock shows the deadline passed (timer resolution)
            raise AgentTimeoutError(timeout=ctx.timeout)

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
        *,
        cached: bool = False,
        is_error: bool = False,
    ) -> ToolExecution:
        if self.hooks is not None:
            after = await self.hooks.tool_after(call, value, False, ctx)
            value, is_error = after.result, after.is_error

        limit = policy.max_result_chars if policy.max_result_chars is not None else self.default_max_result_chars

        if isinstance(value, ToolOutput):  # content plus its sources, trust and cost
            result = ToolResult(tool_call_id=call.id, content=value.text(max_chars=limit), is_error=is_error, metadata=value.metadata())
        else:
            result = ToolResult.from_value(call.id, value, max_chars=limit, is_error=is_error)
        duration = _ms(ctx, started)
        cost = result.metadata.get("cost_usd") if not cached else None
        ctx.emit(ToolCompleted(
            call_id=call.id, tool_name=call.name, result_preview=_preview(result), is_error=is_error, duration_ms=duration, cached=cached,
            cost_usd=float(cost) if isinstance(cost, int | float) else None,
        ))

        return ToolExecution(call, result, duration, attempts, cached, None, approval, ends_run=policy.ends_run and not is_error)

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

    def _deferred(self, call: ToolCall, request: ApprovalRequested) -> ToolExecution:
        """The call waits for a decision; the run pauses. Nothing ran."""
        result = ToolResult.from_value(call.id, f"Waiting for a human to approve '{call.name}'.", max_chars=self.default_max_result_chars)

        return ToolExecution(call, result, deferred=request)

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


def _invalid_arguments(tool: Any, call: ToolCall) -> ToolArgumentsError | None:
    """The schema's verdict on the call's arguments, for tools that have a schema (function tools); else ``None``."""
    validate = getattr(getattr(tool, "schema", None), "validate", None)

    if not callable(validate):
        return None

    try:
        validate(call.arguments)
    except ToolArgumentsError as exc:
        return exc

    return None


def _business_key(policy: ToolPolicy, call: ToolCall) -> str | None:
    """The tool's own idempotency key for this call (``tool:key``), or ``None`` to use the run-based key."""
    if policy.idempotency_key is None:
        return None

    try:
        value = policy.idempotency_key(call.arguments)
    except Exception as exc:
        raise ToolDefinitionError(f"The idempotency_key function of '{call.name}' failed: {type(exc).__name__}: {exc}") from exc

    if not isinstance(value, str) or not value.strip():
        raise ToolDefinitionError(f"The idempotency_key function of '{call.name}' must return a non-empty string.")

    return f"{call.name}:{value}"


def _stored_result(data: Mapping[str, Any] | None, call: ToolCall) -> ToolResult:
    """The result an earlier, completed attempt recorded, addressed to this call."""
    if not data:
        return ToolResult(tool_call_id=call.id, content="")

    return ToolResult.model_validate({**data, "tool_call_id": call.id})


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

    return failure_from_exception(exc, tool_name)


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


_warned_in_memory = False


def _warn_in_memory(tool_name: str) -> None:
    """Say once per process that side effects are remembered in memory only, so a crash can repeat them."""
    global _warned_in_memory

    if _warned_in_memory:
        return

    _warned_in_memory = True
    logger.warning(
        "Tool %r changes the world, and the record that it ran is kept in memory only: after a crash or restart, a "
        "resumed run could do it again. Pass idempotency=SQLiteIdempotencyStore('runs.db') (from orqestra.stores) to "
        "keep the record, or idempotency=InMemoryIdempotencyStore() to accept this and silence the warning.",
        tool_name,
    )
