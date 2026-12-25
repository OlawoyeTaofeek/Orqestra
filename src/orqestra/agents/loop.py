"""The engine behind ``Agent.run``: one run, possibly across several agents.

A run is a series of *segments*. Each segment is one agent working through a ``ToolLoop`` (model call, tools,
repeat), so every rule of the loop and the tool executor applies unchanged: budgets reserved before each call, tool
validation, guards, approvals, timeouts, and the side-effect rules. A segment ends when the agent answers, a limit
stops it, or it calls a handoff tool; then the next agent continues with the conversation.

Around the segments the engine adds what belongs to the whole run: the session (loaded before, saved after, one run
at a time per session), input and output guardrails, the handoff limits, undo on failure, and the run events.
"""

from __future__ import annotations

import contextlib
import json
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, TypeAdapter, ValidationError

from orqestra.agents.durable import PendingApproval, RunStatus, SavedRun, order_tool_results
from orqestra.agents.result import AgentResult, AgentStep, HandoffRecord
from orqestra.agents.session import prepare_history, save_session, session_lock
from orqestra.core.blocks import TextPart, ToolCall
from orqestra.core.context import Budget, RunContext, current_run_context
from orqestra.core.errors import (
    OrqestraError,
    CompensationError,
    ConfigurationError,
    GuardrailViolationError,
    HandoffError,
    OperationCancelledError,
    RunStateError,
)
from orqestra.core.events import (
    ErrorInfo,
    GuardrailTriggered,
    HandoffOccurred,
    RunCancelled,
    RunCompleted,
    RunFailed,
    RunPaused,
    RunResumed,
    RunStarted,
    StepCompleted,
    StepFailed,
    StepStarted,
    StreamEvent,
    preview,
)
from orqestra.core.messages import AIMessage, HumanMessage, Message, SystemMessage, coerce_messages, user
from orqestra.core.protocols import ApprovalDecision, Guardrail, GuardrailStage, SessionRecord, Tool
from orqestra.core.typed_output import to_jsonable
from orqestra.core.usage import Usage
from orqestra.hosted import HostedTool
from orqestra.llm.client import LLM
from orqestra.tools.executor import ToolExecution, ToolExecutor
from orqestra.tools.loop import ToolLoop, ToolLoopResult
from orqestra.tools.decorator import ensure_tool
from orqestra.tools.registry import Toolbox

if TYPE_CHECKING:
    from orqestra.agents.agent import Agent, Handoff

__all__ = ["AgentItem", "RunOptions", "RunState", "execute"]

AgentItem = StreamEvent | ToolExecution | HandoffOccurred
"""What an agent stream yields: the model's stream events, each finished tool call, and each handoff."""

_SCOPE_ATTRIBUTE = "_orqestra_agent_scope"


@dataclass
class RunScope:
    """What an agent run lends to agents it calls as tools: its model, and a place to report their usage."""

    llm: LLM
    sub_usage: list[Usage] = field(default_factory=list)


def provider_of(llm: LLM) -> str:
    """The provider of the model an LLM uses first (``"openai"``, ``"gemini"`` ...), to choose hosted tools."""
    try:
        return str(llm._resolve(None).provider_name)
    except OrqestraError:  # an LLM that cannot resolve its model fails on its first call, with its own error
        return ""


def scope_of(ctx: RunContext | None) -> RunScope | None:
    """The scope of the agent run that ``ctx`` belongs to, if any."""
    return cast("RunScope | None", getattr(ctx, _SCOPE_ATTRIBUTE, None)) if ctx is not None else None


@dataclass
class RunOptions:
    """Per-run options (``agent.run(input, session=..., deps=..., ...)``)."""

    context: RunContext | None = None
    session: str | None = None
    deps: Any = None
    run_id: str | None = None
    timeout: float | None = None
    model_settings: dict[str, Any] = field(default_factory=dict)
    inherit_llm: LLM | None = None
    resume: Resume | None = None


@dataclass
class Resume:
    """A saved run to continue, and the decisions for its pending approvals (by approval id)."""

    saved: SavedRun
    decisions: dict[str, ApprovalDecision] = field(default_factory=dict)


class RunState:
    """Filled in by ``execute``; read by the stream once the run is over."""

    def __init__(self) -> None:
        self.result: AgentResult[Any] | None = None


# ============================================================================
# THE RUN
# ============================================================================


async def execute(
    agent: Agent[Any], prompt: Any, options: RunOptions, state: RunState, *, streaming: bool
) -> AsyncGenerator[AgentItem, None]:
    """Run ``agent`` on ``prompt``; yields stream items when ``streaming``, and always stores the result in ``state``."""
    given = options.context if options.context is not None else current_run_context()
    llm = agent.llm or options.inherit_llm or (scope.llm if (scope := scope_of(given)) is not None else None)

    if llm is None:
        raise ConfigurationError(
            f"Agent '{agent.name}' has no model. Give it one (oq.Agent('openai:gpt-4o-mini', ...)), or call it from "
            "an agent that has one (handoff or as_tool)."
        )

    ctx = _run_context(agent, llm, given, options)
    owned = given is None
    began = ctx.clock.monotonic()

    def emit(event: RunStarted | RunCompleted | RunFailed | RunCancelled | RunPaused) -> None:
        if owned:
            ctx.emit(event)
        elif isinstance(event, RunPaused):
            ctx.emit(StepCompleted(step_type="agent", name=agent.name))
        elif isinstance(event, RunStarted):  # an agent run inside another run is a step of it, on its own span
            ctx.emit(StepStarted(step_type="agent", name=agent.name))
        elif isinstance(event, RunCompleted):
            ctx.emit(StepCompleted(step_type="agent", name=agent.name, duration_ms=event.duration_ms))
        elif isinstance(event, RunFailed):
            ctx.emit(StepFailed(step_type="agent", name=agent.name, error=event.error, duration_ms=event.duration_ms))
        else:
            ctx.emit(StepFailed(step_type="agent", name=agent.name, error=ErrorInfo(type="RunCancelled", code="cancelled", message=event.reason or "")))

    guarded = bool(agent.input_guardrails) or (llm.hooks is not None and bool(llm.hooks.names("run.start")))
    shown = options.resume.saved.input if options.resume is not None else _prompt_text(prompt)
    emit(RunStarted(name=agent.name, kind="agent", model=llm.model, input_preview=None if guarded else preview(shown)))

    if options.resume is not None and owned:
        ctx.emit(RunResumed(from_step=options.resume.saved.rounds))

    run = _Run(agent, llm, ctx, options, streaming=streaming)

    try:
        store = agent.session_store if options.session is not None else None
        lock = session_lock(store, options.session) if store is not None and options.session is not None else contextlib.nullcontext()

        async with lock:
            record = await store.load(options.session) if store is not None and options.session is not None else None
            items = run.segments(prompt, record)

            async with contextlib.aclosing(items):
                async for item in items:
                    yield item

            result = await run.finish()

            if store is not None and record is not None and result.new_messages and not result.paused:
                summary = [run.summary] if run.summary is not None else []
                await save_session(store, record.session_id, [*summary, *result.new_messages], expected_version=record.version)
    except Exception as exc:
        if agent.undo_on_failure and ctx.side_effects:
            await run.undo(exc)

        await run.save_failure(exc)

        if isinstance(exc, OperationCancelledError):
            emit(RunCancelled(reason=str(exc)))
        else:
            emit(RunFailed(error=ErrorInfo.from_exception(exc), usage=ctx.usage, duration_ms=_since(ctx, began)))

        raise
    except BaseException:
        emit(RunCancelled(reason="The run was stopped before it finished."))

        raise

    state.result = result

    if result.paused:
        emit(RunPaused(reason="Waiting for approval.", approval_id=result.pending_approvals[0].approval_id))
        return

    emit(
        RunCompleted(
            output_preview=preview(result.text),
            usage=result.usage,
            iterations=len(result.steps),
            duration_ms=_since(ctx, began),
            finish_reason=result.response.finish_reason if result.response is not None else "stop",
        )
    )


def check_deps(agent: Agent[Any], deps: Any) -> None:
    """Refuse a run whose ``deps`` are missing or of the wrong type for an agent with ``deps_type``."""
    wanted = agent.deps_type

    if wanted is None:
        return

    try:
        fits = isinstance(deps, wanted)
    except TypeError:  # a typing construct isinstance cannot check (a TypedDict, a Protocol): trust the type checker
        return

    if not fits:
        given = "no deps" if deps is None else f"deps of type {type(deps).__name__}"
        raise ConfigurationError(f"Agent '{agent.name}' needs deps={_type_name(wanted)}(...) for every run; it got {given}.")


def _type_name(kind: Any) -> str:
    return str(getattr(kind, "__name__", kind))


def _run_context(agent: Agent[Any], llm: LLM, given: RunContext | None, options: RunOptions) -> RunContext:
    if given is None:
        ctx = llm.new_context(run_id=options.run_id, agent=agent.name, session_id=options.session, timeout=options.timeout)
    else:
        ctx = given.child(timeout=options.timeout)
        ctx.agent = agent.name

        if options.session is not None:
            ctx.session_id = options.session

    if options.deps is not None:
        ctx.deps = options.deps

    if agent.max_cost_usd is not None:
        ctx.budget = Budget(max_cost_usd=agent.max_cost_usd, name=f"agent:{agent.name}", parent=ctx.budget)

    setattr(ctx, _SCOPE_ATTRIBUTE, RunScope(llm))

    return ctx


class _Run:
    """One run's moving parts."""

    def __init__(self, entry: Agent[Any], llm: LLM, ctx: RunContext, options: RunOptions, *, streaming: bool) -> None:
        self.entry = entry
        self.llm = llm
        self.ctx = ctx
        self.options = options
        self.streaming = streaming
        self.steps: list[AgentStep] = []
        self.path: list[str] = []
        self.handoffs: list[HandoffRecord] = []
        self.tools: dict[str, Tool] = {}
        self.transcript: list[Message] = []
        self.shown_before = 0
        self.last: ToolLoopResult | None = None
        self.last_agent: Agent[Any] = entry
        self.summary: SystemMessage | None = None
        self.extra_usage: list[Usage] = []  # model calls outside the segments (history summaries)
        self._result: AgentResult[Any] | None = None
        self.checkpointer = entry.checkpointer
        self.paused: list[PendingApproval] = []
        self.rounds_before = 0  # rounds saved before this process resumed the run
        self.input_text: str | None = None
        self._last_checkpoint: str | None = None
        self._resumed_messages: list[Message] = []
        self._ended_on_resume: ToolExecution | None = None  # an approved ``ends_run`` call: the run's answer

    # --------------------------------------------------------------- segments
    async def segments(self, prompt: Any, record: SessionRecord | None) -> AsyncGenerator[AgentItem, None]:
        entry = self.entry
        check_deps(entry, self.ctx.deps)  # before anything costs money

        if self.options.resume is not None:
            active, messages = await self._restore(self.options.resume)

            async for item in self._decided(active, messages, self.options.resume):
                yield item

            messages = self._resumed_messages

            if self._ended_on_resume is not None:  # the approved call gave the answer: the model is not asked again
                self.path.append(active.name)
                self.last_agent = active
                return
        else:
            active, messages = await self._start(prompt, record)

        async for item in self._segments(active, messages):
            yield item

    async def _start(self, prompt: Any, record: SessionRecord | None) -> tuple[Agent[Any], list[Message]]:
        entry = self.entry
        self.input_text = _prompt_text(prompt)
        earlier = list(record.messages) if record is not None else []
        new = await self._guard_input(_input_messages(entry, prompt))  # first: a blocked input costs nothing
        prepared = await prepare_history(entry.history, earlier, llm=entry.llm or self.llm, ctx=self.ctx)
        shown, self.summary = prepared.shown, prepared.summary

        if prepared.usage is not None:
            self.extra_usage.append(prepared.usage)

        self.transcript = [*shown, *new]
        self.shown_before = len(shown)
        messages = list(self.transcript)
        await self._save("running", entry, messages)  # from here a crash can be resumed

        return entry, messages

    async def _segments(self, active: Agent[Any], messages: list[Message]) -> AsyncGenerator[AgentItem, None]:
        entry, llm, note = self.entry, self.llm, None
        visits: Counter[str] = Counter()

        while True:
            check_deps(active, self.ctx.deps)
            visits[active.name] += 1
            self.path.append(active.name)
            llm = active.llm or llm
            loop, handoffs = await self._loop_for(active, llm, note)
            segment_ctx = self.ctx.child()
            segment_ctx.agent = active.name

            if self.checkpointer is not None:
                loop.on_round = self._saver(active, given=len(messages))

            if active is not entry and active.max_cost_usd is not None:
                segment_ctx.budget = Budget(max_cost_usd=active.max_cost_usd, name=f"agent:{active.name}", parent=self.ctx.budget)

            settings = {**active.model_settings, **self.options.model_settings}

            if active.output_type is not None:
                settings.setdefault("response_format", active.output_type)

            if self.streaming or self.ctx.bus.asks_for("llm.text.delta"):  # streamed for the caller, or a live view
                stream = loop.astream(messages, context=segment_ctx, **settings)

                async for item in stream:
                    if self.streaming:
                        yield item

                result = stream.result
            else:
                result = await loop.arun(messages, context=segment_ctx, **settings)

            self._record(active, result, given=len(messages))

            if result.stop_reason == "paused":  # a tool waits for a person: save, and end this process's part
                self.paused = [_pending(active, execution) for execution in result.pending]
                self.last_agent = active
                await self._save("paused", active, list(result.messages))
                break

            ending = result.ended_by
            target = handoffs.get(ending.call.name) if ending is not None else None

            if target is None:
                self.last_agent = active
                break

            payload = target.parse(ending.call.arguments) if ending is not None else None
            self._check_limits(visits, target.agent.name)
            record_ = HandoffRecord(active.name, target.agent.name, payload, target.history)
            self.handoffs.append(record_)
            event = HandoffOccurred(
                from_agent=active.name,
                to_agent=target.agent.name,
                call_id=ending.call.id if ending is not None else None,
                payload_preview=preview(to_jsonable(payload)) if payload is not None else None,
                history=target.history,
            )
            self.ctx.emit(event)
            yield event

            note = _handoff_note(active.name, payload)

            if target.history == "none":
                messages = [user(_payload_text(payload) or "Continue the task you were handed.")]
            else:
                messages = list(result.messages)

            active = target.agent

    def _record(self, active: Agent[Any], result: ToolLoopResult, *, given: int) -> None:
        """Keep a segment's steps, and add the messages it produced (after the ``given`` it started from)."""
        offset = len(self.steps)

        for step in result.steps:
            self.steps.append(AgentStep(active.name, offset + step.index, step.response, step.executions))

        self.transcript.extend(result.messages[given:])
        self.last = result

    def _check_limits(self, visits: Counter[str], target: str) -> None:
        entry = self.entry

        if len(self.handoffs) >= entry.max_handoffs:
            raise HandoffError(
                f"The run reached max_handoffs ({entry.max_handoffs}): {' -> '.join([*self.path, target])}.",
                path=[*self.path, target],
                limit="max_handoffs",
            )

        if visits[target] >= entry.max_visits:
            raise HandoffError(
                f"Agent '{target}' would run more than max_visits ({entry.max_visits}) times in one run: "
                f"{' -> '.join([*self.path, target])}. The agents keep handing the conversation back and forth.",
                path=[*self.path, target],
                limit="max_visits",
            )

    async def _loop_for(self, active: Agent[Any], llm: LLM, note: str | None) -> tuple[ToolLoop, dict[str, Handoff]]:
        collected, handoffs = await active._collect_tools()
        provider = provider_of(llm)
        tools: list[Any] = []
        hosted: list[Any] = []

        for item in collected:
            chosen = item.resolve(provider) if isinstance(item, HostedTool) else item
            (hosted if isinstance(chosen, HostedTool) else tools).append(chosen if isinstance(chosen, HostedTool) else ensure_tool(chosen))

        for item in tools:
            self.tools.setdefault(item.spec.name, item)

        executor = ToolExecutor(
            Toolbox(*tools),
            hooks=llm.hooks,
            guards=active.guards,
            approvals=active.approvals,
            idempotency=active.idempotency,
            default_timeout=active.tool_timeout,
            defer_approvals=self.checkpointer is not None,  # a durable run pauses for a person instead of refusing
        )
        system = await active._system_prompt(self.ctx, note)
        loop = ToolLoop(
            llm,
            executor,
            system=system,
            max_steps=active.max_rounds,
            max_repeats=active.max_repeats,
            on_limit=active.on_limit,
            output_retries=active.output_retries,
            hosted=[tool.spec for tool in hosted],
        )

        return loop, handoffs

    # ------------------------------------------------------------ guardrails
    async def _guard_input(self, messages: list[Message]) -> list[Message]:
        guards = list(self.entry.input_guardrails)

        if not guards:
            return messages

        checked: list[Message] = []

        for message in messages:
            if isinstance(message, HumanMessage) and message.text:
                text = await self._check(guards, message.text, "input")

                if text != message.text:
                    message = _with_text(message, text)

            checked.append(message)

        return checked

    async def _check(self, guards: Sequence[Guardrail], text: str, stage: GuardrailStage) -> str:
        for guard in guards:
            verdict = await guard.check(text, stage=stage)

            if verdict.action == "allow":
                continue

            self.ctx.emit(GuardrailTriggered(guardrail=guard.name, stage=stage, action=verdict.action, detail=verdict.reason))

            if verdict.action == "block":
                raise GuardrailViolationError(
                    f"Guardrail '{guard.name}' blocked the {stage}" + (f": {verdict.reason}" if verdict.reason else "."),
                    guardrail=guard.name,
                    stage=stage,
                )

            if verdict.action == "redact" and verdict.content is not None:
                text = verdict.content

        return text

    # ---------------------------------------------------------------- result
    def result(self) -> AgentResult[Any]:
        if self._result is not None:
            return self._result

        raise RuntimeError("The agent run has not finished.")  # pragma: no cover

    def _typed(self, tool_name: str, agent: Agent[Any], text: str) -> Any:
        """A run ended by a tool: its answer as the agent's ``output_type``, or the type ``oq.toolkit.finish`` was
        given; the text when there is no type or it does not fit."""
        tool = self.tools.get(tool_name)
        kind = agent.output_type or getattr(getattr(tool, "fn", None), "output_type", None)

        if kind is None or kind is str:
            return text

        try:
            return TypeAdapter(kind).validate_json(text)
        except ValidationError:
            return text

    async def finish(self) -> AgentResult[Any]:
        last, agent = self.last, self.last_agent
        ending = self._ended_on_resume or (last.ended_by if last is not None else None)
        assert last is not None or ending is not None

        if self.paused:
            self._result = AgentResult(
                output=None, text="", messages=list(self.transcript), new_messages=self.transcript[self.shown_before :],
                steps=tuple(self.steps), path=tuple(self.path), handoffs=tuple(self.handoffs), stop_reason="paused",
                run_id=self.ctx.run_id, trace_id=self.ctx.trace_id, session_id=self.options.session, usage=self._usage(),
                status="paused", pending_approvals=tuple(self.paused),
            )

            return self._result

        if ending is not None:
            content = ending.result.content
            text = content if isinstance(content, str) else "\n".join(p.text for p in content if isinstance(p, TextPart))
            output: Any = self._typed(ending.call.name, agent, text)
        else:
            assert last is not None
            text = last.text
            output = last.parsed if agent.output_type is not None else text

            if agent.output_type is not None and isinstance(output, BaseModel):
                text = output.model_dump_json()

        guards = _unique([*self.entry.output_guardrails, *agent.output_guardrails])

        if guards and text:
            cleaned = await self._check(guards, text, "output")

            if cleaned != text:
                text = cleaned
                output = cleaned if not isinstance(output, BaseModel) else output
                self._replace_answer(cleaned)

        usage = self._usage()

        self._result = AgentResult(
            output=output,
            text=text,
            messages=list(self.transcript),
            new_messages=self.transcript[self.shown_before :],
            steps=tuple(self.steps),
            path=tuple(self.path),
            handoffs=tuple(self.handoffs),
            stop_reason=last.stop_reason if last is not None and self._ended_on_resume is None else "tool",
            run_id=self.ctx.run_id,
            trace_id=self.ctx.trace_id,
            session_id=self.options.session,
            usage=usage,
        )
        await self._save("completed", agent, list(last.messages) if last is not None and self._ended_on_resume is None else list(self._resumed_messages), output=text)

        return self._result

    def _usage(self) -> Usage:
        scope = scope_of(self.ctx)
        spent = [e.result.metadata["cost_usd"] for step in self.steps for e in step.executions if isinstance(e.result.metadata.get("cost_usd"), (int, float))]
        tools = [Usage(cost_usd=float(sum(spent)))] if spent else []  # paid tools (a search), charged with oq.tools.paid

        return Usage.sum([*(step.response.usage for step in self.steps), *self.extra_usage, *tools, *(scope.sub_usage if scope is not None else [])])

    # ---------------------------------------------------------------- durable
    def _saver(self, active: Agent[Any], *, given: int) -> Callable[[list[Message]], Awaitable[None]]:
        async def save(messages: list[Message]) -> None:
            await self._save("running", active, messages, extra=messages[given:])

        return save

    async def _save(
        self, status: RunStatus, active: Agent[Any], messages: list[Message], *, extra: Sequence[Message] = (), output: str | None = None, error: str | None = None
    ) -> None:
        """Save the run (a durable run only): what the speaking agent sees next, the whole transcript, pending calls."""
        if self.checkpointer is None:
            return

        rounds = self.rounds_before + len(self.steps) + (1 if extra else 0)
        saved = SavedRun(
            run_id=self.ctx.run_id, agent=self.entry.name, active_agent=active.name, status=status, messages=messages,
            transcript=[*self.transcript, *extra], shown_before=self.shown_before, pending=self.paused if status == "paused" else [],
            usage=self._usage(), rounds=rounds, step=self.ctx.step, input=preview(self.input_text) if self.input_text else None, output=output,
            error=error, session_id=self.options.session, path=list(self.path),
        )
        checkpoint = saved.to_checkpoint(parent_id=self._last_checkpoint)
        await self.checkpointer.put(checkpoint)
        self._last_checkpoint = checkpoint.id

    async def save_failure(self, error: Exception) -> None:
        """Record that the run failed (a crash leaves it 'running' instead, which ``resume`` continues)."""
        with contextlib.suppress(Exception):  # the run's own error is the one to report
            last = self.last.messages if self.last is not None else self.transcript
            await self._save("failed", self.last_agent, list(last), error=f"{type(error).__name__}: {error}")

    async def _restore(self, resume: Resume) -> tuple[Agent[Any], list[Message]]:
        saved = resume.saved
        active = _find_agent(self.entry, saved.active_agent)
        self.transcript = list(saved.transcript)
        self.shown_before = saved.shown_before
        self.path = list(saved.path)
        self.rounds_before = saved.rounds
        self.input_text = saved.input
        self.ctx.continue_from_step(saved.step)  # the same steps get the same tool idempotency keys as before a crash
        self.extra_usage.append(saved.usage)  # the run's cost so far is part of this result

        if saved.usage.cost_usd:
            with contextlib.suppress(Exception):  # counts against the run's budget; over it, the next call refuses
                await self.ctx.arecord_usage(saved.usage)

        return active, list(saved.messages)

    async def _decided(self, active: Agent[Any], messages: list[Message], resume: Resume) -> AsyncGenerator[AgentItem, None]:
        """Run (or decline) the calls that waited for a person, then continue from the completed tool results."""
        self._resumed_messages = messages
        pending = resume.saved.pending

        if not pending:
            return

        loop, handoffs = await self._loop_for(active, active.llm or self.llm, None)
        segment_ctx = self.ctx.child()
        segment_ctx.agent = active.name
        results: dict[str, Message] = {}

        for item in pending:
            execution = await loop.executor.execute(item.call, segment_ctx, decision=resume.decisions[item.approval_id], approval_id=item.approval_id)
            results[item.call.id] = execution.message

            if execution.ends_run and not execution.is_error and item.call.name not in handoffs and self._ended_on_resume is None:
                self._ended_on_resume = execution

            if self.streaming:
                yield execution

        calls = _last_calls(messages)
        self._resumed_messages = order_tool_results(messages, calls, results)
        self.transcript = order_tool_results(self.transcript, calls, results)
        await self._save("running", active, self._resumed_messages)

    def _replace_answer(self, text: str) -> None:
        for index in range(len(self.transcript) - 1, -1, -1):
            message = self.transcript[index]

            if isinstance(message, AIMessage) and not message.tool_calls:
                self.transcript[index] = message.model_copy(update={"content": [TextPart(text=text)]})

                return

    # ------------------------------------------------------------------ undo
    async def undo(self, error: Exception) -> None:
        """Reverse the run's side effects (newest first); a failed undo replaces ``error`` with ``CompensationError``."""
        executor = ToolExecutor(Toolbox(*self.tools.values()), idempotency=self.entry.idempotency)

        try:
            report = await executor.undo(self.ctx)
        except CompensationError as failure:
            raise failure from error

        if report.undone:
            error.add_note(f"Undone because the run failed: {', '.join(e.tool_name for e in report.undone)}.")

        if report.skipped:
            error.add_note(f"Not undone (no undo function): {', '.join(e.tool_name for e in report.skipped)}.")


# ============================================================================
# HELPERS
# ============================================================================


def _input_messages(agent: Agent[Any], prompt: Any) -> list[Message]:
    """The new messages of this run: text, messages, or an ``input_type`` object (sent as JSON)."""
    if isinstance(prompt, BaseModel) or (agent.input_type is not None and isinstance(prompt, dict)):
        if agent.input_type is not None:
            from orqestra.core.typed_output import validate_structured

            prompt = validate_structured(agent.input_type, to_jsonable(prompt))

        return [user(json.dumps(to_jsonable(prompt), ensure_ascii=False))]

    messages = coerce_messages(prompt)

    if not messages:
        raise ValueError("An agent run needs some input: a message, or a list of messages.")

    return messages


def _prompt_text(prompt: Any) -> str | None:
    if isinstance(prompt, str):
        return prompt

    try:
        messages = coerce_messages(prompt)
    except Exception:  # noqa: BLE001 - only for a preview
        return None

    return messages[-1].text if messages else None


def _with_text(message: HumanMessage, text: str) -> HumanMessage:
    """``message`` with its text replaced (pictures and other parts are kept)."""
    if isinstance(message.content, str):
        return message.model_copy(update={"content": text})

    others = [part for part in message.content if not isinstance(part, TextPart)]

    return message.model_copy(update={"content": [TextPart(text=text), *others]})


def _payload_text(payload: Any) -> str | None:
    if payload is None:
        return None

    data = to_jsonable(payload)

    if isinstance(data, dict) and set(data) == {"reason"}:
        return str(data["reason"]) if data["reason"] else None

    return json.dumps(data, ensure_ascii=False)


def _handoff_note(source: str, payload: Any) -> str:
    text = f"The agent '{source}' handed this conversation to you. Continue it yourself; do not mention the handover."
    details = _payload_text(payload)

    return text + (f"\nWhat it passed on: {details}" if details else "")


def _unique(guards: Sequence[Guardrail]) -> list[Guardrail]:
    seen: set[int] = set()
    out: list[Guardrail] = []

    for guard in guards:
        if id(guard) not in seen:
            seen.add(id(guard))
            out.append(guard)

    return out


def _since(ctx: RunContext, began: float) -> float:
    return max(0.0, (ctx.clock.monotonic() - began) * 1000.0)


def _pending(active: Agent[Any], execution: ToolExecution) -> PendingApproval:
    request = execution.deferred
    assert request is not None

    return PendingApproval(approval_id=request.approval_id, agent=active.name, call=execution.call, reason=request.reason, requested_at=request.timestamp)


def _last_calls(messages: Sequence[Message]) -> list[ToolCall]:
    """The tool calls of the model's latest message that asked for some."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.tool_calls:
            return list(message.tool_calls)

    return []


def _find_agent(entry: Agent[Any], name: str) -> Agent[Any]:
    """The agent called ``name`` among ``entry`` and the agents it can hand to (directly or further on)."""
    seen: set[int] = set()
    queue: list[Agent[Any]] = [entry]

    while queue:
        agent = queue.pop(0)

        if id(agent) in seen:
            continue

        seen.add(id(agent))

        if agent.name == name:
            return agent

        queue.extend(handoff.agent for handoff in agent._handoff_map().values())

    raise RunStateError(f"The saved run was speaking with agent '{name}', which '{entry.name}' can no longer reach.", status="paused")
