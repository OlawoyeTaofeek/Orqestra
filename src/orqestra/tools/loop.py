# src/orqestra/tools/loop.py
"""``run_tools`` and ``ToolLoop``: let a model use tools until it has an answer.

``run_tools`` runs the calls of *one* model turn. ``ToolLoop`` runs the whole conversation: ask the model, run the
tools it asks for, give it the results, and repeat until it answers::

    loop = ToolLoop(llm, [get_weather, search], max_steps=8, max_cost_usd=0.05)
    result = loop.run("Do I need an umbrella in Lagos today?")   # or: await loop.arun(...)
    result.text          # the answer
    result.steps         # every model call and the tools it ran
    result.cost_usd      # what the model calls cost

    result = loop.run([*result.messages, oq.user("And in Abuja?")])   # continue the conversation

Every model call goes through ``LLM`` (routing, retry, fallback, hooks, events) and every tool call through
``ToolExecutor`` (validation, guards, approval, timeouts, side-effect rules), so the loop adds no second set of rules.
A tool that fails does not end the run: the model reads the error and can try something else.

Three limits stop a run that is not getting anywhere: ``max_steps`` (model calls), ``max_cost_usd`` and
``max_repeats`` (the same call giving the same result again and again). By default a limit raises; with
``on_limit="return"`` the partial result comes back with ``stop_reason`` saying which limit it was. Either way, the tool
calls the model was still asking for are **not** run: nobody would read their results, and they may have side effects.

``Agent`` (Stage 3) is built on top of this loop.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from orqestra.core.blocks import ToolCall, ToolResult
from orqestra.core.context import Budget, RunContext, current_run_context
from orqestra.core.errors import (
    BudgetExceededError,
    CompensationError,
    ConfigurationError,
    LoopDetectedError,
    MaxIterationsExceededError,
    OperationCancelledError,
    StructuredOutputError,
)
from orqestra.core.events import (
    ErrorInfo,
    RunCancelled,
    RunCompleted,
    RunFailed,
    RunPaused,
    RunStarted,
    StepCompleted,
    StepFailed,
    StepStarted,
    StreamEvent,
    TextDelta,
    preview,
)
from orqestra.core.hooks import HookManager, _input_text
from orqestra.core.messages import Message, PromptInput, coerce_messages, user
from orqestra.core.protocols import ApprovalHandler, IdempotencyStore, ToolRegistry
from orqestra.core.types import ChatRequest, ChatResponse, ToolChoice, ToolSpec
from orqestra.core.usage import Usage
from orqestra.llm.client import LLM
from orqestra.llm.streaming import run_sync
from orqestra.tools.executor import ToolExecution, ToolExecutor, _canonical
from orqestra.tools.guards import ToolGuard
from orqestra.tools.registry import Toolbox

__all__ = [
    "StopReason",
    "SyncToolLoopStream",
    "ToolLoop",
    "ToolLoopResult",
    "ToolLoopStep",
    "ToolLoopStream",
    "arun_tools",
    "run_tools",
]

StopReason = Literal["final", "tool", "max_steps", "repeated_calls", "budget", "paused"]
"""Why a ``ToolLoop`` ended: the model answered (``final``), a tool declared ``ends_run`` succeeded (``tool``), or
which limit stopped it."""

ToolsLike = Toolbox | ToolRegistry | Iterable[Any]


# ============================================================================
# ONE TURN
# ============================================================================


async def arun_tools(
    calls: Sequence[ToolCall],
    tools: ToolsLike,
    context: RunContext | None = None,
    *,
    hooks: HookManager | None = None,
    guards: Iterable[ToolGuard] = (),
    approvals: ApprovalHandler | None = None,
    timeout: float | None = 60.0,
    max_parallel: int = 8,
) -> list[ToolExecution]:
    """Run the tool calls of one model turn yourself, and return the outcomes in the same order.

    Use this when you write your own loop around ``llm.chat``; ``ToolLoop`` and ``Agent`` do it for you. The
    same safety rules apply: argument checks, guards, approvals, timeouts and "never twice" for tools with
    side effects.

    Calls run in parallel, except tools declared ``parallel_safe=False``. A failing, unknown or badly called tool
    gives an error *result* (``execution.is_error``) the model can read, not an exception.

    Example:
        ```python
        response = await llm.achat(messages, tools=[get_weather])
        done = await oq.arun_tools(response.tool_calls, [get_weather])
        messages += [response.message, *(execution.message for execution in done)]
        ```

    Args:
        calls: ``response.tool_calls``.
        tools: The same tools the model was offered.
        context: The run (budget, cancellation, events). Defaults to the active run, if any.
        hooks, guards, approvals: As in ``ToolExecutor``. Without ``approvals``, a call that needs one is denied.
        timeout: Seconds a tool may run when it declares none (``None``: no limit).
        max_parallel: How many calls may run at once.
    """
    executor = ToolExecutor(tools, hooks=hooks, guards=guards, approvals=approvals, default_timeout=timeout, max_parallel=max_parallel)

    return await executor.execute_many(calls, context if context is not None else current_run_context())


def run_tools(
    calls: Sequence[ToolCall],
    tools: ToolsLike,
    context: RunContext | None = None,
    *,
    hooks: HookManager | None = None,
    guards: Iterable[ToolGuard] = (),
    approvals: ApprovalHandler | None = None,
    timeout: float | None = 60.0,
    max_parallel: int = 8,
) -> list[ToolExecution]:
    """Run the tool calls of one model turn yourself (the synchronous form of ``arun_tools``).

    Example:
        ```python
        import orqestra as oq


        @oq.tool
        def get_price(item: str) -> int:
            \"\"\"Today's price of an item at the market, in naira.\"\"\"
            return {"rice": 85000}.get(item.lower(), 0)


        llm = oq.LLM("openai:gpt-4o-mini")
        messages = [oq.user("How much is rice today?")]
        response = llm.chat(messages, tools=[get_price])

        done = oq.run_tools(response.tool_calls, [get_price])
        messages += [response.message, *(execution.message for execution in done)]
        print(llm.chat(messages, tools=[get_price]).text)
        ```
    """
    return run_sync(
        arun_tools(calls, tools, context, hooks=hooks, guards=guards, approvals=approvals, timeout=timeout, max_parallel=max_parallel)
    )


# ============================================================================
# RESULT
# ============================================================================


@dataclass(frozen=True, slots=True)
class ToolLoopStep:
    """One round: a model call and the tools it asked for.

    Attributes:
        index: 1 for the first model call.
        response: What the model answered (its cost, routing and attempts are on it).
        executions: The tool calls that ran, in the order the model asked for them.
    """

    index: int
    response: ChatResponse
    executions: tuple[ToolExecution, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolLoopResult:
    """What a ``ToolLoop`` run produced.

    The most-used values are properties: ``text`` (the answer), ``parsed`` (with ``response_format``),
    ``executions`` (every tool call that ran), ``usage`` and ``cost_usd`` (every model call together),
    ``finished`` and ``response`` (the last model response).

    Attributes:
        messages: The whole conversation (your messages, the model's, the tool results). Always valid to send again.
        steps: Every round, in order.
        stop_reason: ``final`` when the model answered, ``tool`` when an ``ends_run`` tool ended it, else the limit
            that stopped the run.
        run_id: The run these steps belong to (the id on every event).
        pending: With ``stop_reason="paused"``: the calls waiting for a human's decision (``execution.deferred``).
            ``messages`` then ends with the model's tool calls and the results of the calls that did run.
    """

    messages: list[Message]
    steps: tuple[ToolLoopStep, ...]
    stop_reason: StopReason
    run_id: str
    pending: tuple[ToolExecution, ...] = ()

    @property
    def response(self) -> ChatResponse:
        """The last model response."""
        return self.steps[-1].response

    @property
    def text(self) -> str:
        """The text of the last model response: the answer, when ``finished``."""
        return self.response.text

    @property
    def parsed(self) -> Any:
        """The validated object, when ``response_format`` was given."""
        return self.response.parsed

    @property
    def finished(self) -> bool:
        """Whether the run ended normally: the model answered, or an ``ends_run`` tool gave the answer."""
        return self.stop_reason in ("final", "tool")

    @property
    def ended_by(self) -> ToolExecution | None:
        """The ``ends_run`` tool call that ended the run (``stop_reason == "tool"``), else ``None``."""
        if self.stop_reason != "tool" or not self.steps:
            return None

        return next((e for e in self.steps[-1].executions if e.ends_run), None)

    @property
    def executions(self) -> list[ToolExecution]:
        """Every tool call that ran, across all steps."""
        return [execution for step in self.steps for execution in step.executions]

    @property
    def usage(self) -> Usage:
        """Tokens and cost of this loop's model calls, added up."""
        return Usage.sum(step.response.usage for step in self.steps)

    @property
    def cost_usd(self) -> float | None:
        """Cost of the model calls (``None`` when no price is known, never a made-up zero)."""
        return self.usage.cost_usd

    def __repr__(self) -> str:
        cost = "unknown cost" if self.cost_usd is None else f"${self.cost_usd:.6f}"
        head = f"ToolLoopResult({self.stop_reason}, {len(self.steps)} steps, {len(self.executions)} tool calls, {cost})"
        lines = [head]

        for step in self.steps:
            lines.append(f"  {step.index}. {step.response.provider}/{step.response.model}")

            for execution in step.executions:
                status = "ERROR " if execution.is_error else ""
                lines.append(
                    f"       {execution.call.name}({preview(execution.call.arguments, 80)}) -> {status}"
                    f"{preview(execution.result.content, 80)}  [{execution.duration_ms:.0f} ms]"
                )

        lines.append(f"  text: {preview(self.text, 200)!r}")

        return "\n".join(lines)


# ============================================================================
# STREAMS
# ============================================================================

ToolLoopItem = StreamEvent | ToolExecution


class ToolLoopStream:
    """The run as it happens: the model's stream events, and a ``ToolExecution`` after each tool call finishes.

    >>> stream = loop.astream("What is the weather in Lagos?")
    >>> async for item in stream:
    ...     if isinstance(item, oq.ToolExecution): print("ran", item.call.name)
    >>> stream.result.cost_usd

    Each model call has its own ``StreamStart`` and ``StreamEnd``. As with ``llm.astream``, a streamed model call is
    retried, and falls back to the next model, only until its first content arrives.
    """

    def __init__(self, items: AsyncGenerator[ToolLoopItem, None], state: _State) -> None:
        self._items = items
        self._state = state

    def __aiter__(self) -> ToolLoopStream:
        return self

    async def __anext__(self) -> ToolLoopItem:
        return await self._items.__anext__()

    @property
    def result(self) -> ToolLoopResult:
        """The complete result. Available once the stream has been fully read."""
        if self._state.result is None:
            raise RuntimeError("The stream has not finished: read it to the end (or call collect()) before using .result.")

        return self._state.result

    async def text(self) -> AsyncIterator[str]:
        """Only the text pieces (including anything the model says before it calls a tool)."""
        async for item in self:
            if isinstance(item, TextDelta):
                yield item.text

    async def collect(self) -> ToolLoopResult:
        """Read the rest of the stream and return the result."""
        async for _ in self:
            pass

        return self.result

    async def aclose(self) -> None:
        """Stop the run early."""
        await self._items.aclose()


class SyncToolLoopStream:
    """Synchronous view of a ``ToolLoopStream`` (``for item in loop.stream(...)``)."""

    def __init__(self, inner: ToolLoopStream) -> None:
        self._inner = inner

    def __iter__(self) -> Iterator[ToolLoopItem]:
        return self

    def __next__(self) -> ToolLoopItem:
        try:
            return run_sync(self._inner.__anext__())
        except StopAsyncIteration:
            raise StopIteration from None

    @property
    def result(self) -> ToolLoopResult:
        return self._inner.result

    def text(self) -> Iterator[str]:
        """Only the text pieces."""
        for item in self:
            if isinstance(item, TextDelta):
                yield item.text

    def collect(self) -> ToolLoopResult:
        for _ in self:
            pass

        return self.result

    def close(self) -> None:
        run_sync(self._inner.aclose())


# ============================================================================
# THE LOOP
# ============================================================================


class _State:
    """What one run has done so far (a ``ToolLoop`` itself keeps nothing between runs)."""

    def __init__(self) -> None:
        self.messages: list[Message] = []
        self.steps: list[ToolLoopStep] = []
        self.result: ToolLoopResult | None = None
        self.last_calls: tuple[str, ...] = ()
        self.last_results: tuple[str, ...] = ()
        self.repeats = 0
        self.output_retries = 0
        self.pending: list[ToolExecution] = []

    def seen(self, calls: tuple[str, ...], executions: Sequence[ToolExecution]) -> None:
        """Count rounds in a row that made the same calls and got the same results."""
        results = tuple(f"{e.is_error}:{e.result.content!r}" for e in executions)
        same = calls == self.last_calls and results == self.last_results
        self.repeats = self.repeats + 1 if same else 1
        self.last_calls, self.last_results = calls, results


class ToolLoop:
    """Calls a model and runs its tools until the model answers.

    ``ToolLoop`` is the plain tool loop: a client, a list of tools and limits. ``Agent`` is built on the same
    engine and adds instructions, typed answers, sessions, teams and durable runs; use ``ToolLoop`` when you
    want the loop and nothing else, for example inside your own framework.

    Each round, the model is called with the conversation and the tools. If it asks for tools, they run (in
    parallel where allowed), their results are added to the conversation, and the model is called again. The
    loop ends when the model answers, an ``ends_run`` tool succeeds, or a limit stops it. A loop holds no
    state between runs: reuse it, and share it between concurrent runs.

    Args:
        llm: The client to ask. Its hooks, routing, retry and fallback apply to every model call.
        tools: Tools, a ``Toolbox``, or a ``ToolExecutor`` you configured yourself.
        system: System prompt sent with every model call. It is not stored in ``result.messages``, so continuing a
            conversation never repeats it.
        max_steps: Most model calls in one run.
        max_cost_usd: Most the model calls of one run may cost. Each call reserves its worst case first, so the run
            never spends more (a call without ``max_tokens`` is capped to what is left). Needs a model with a known
            price: a limit that cannot be checked is an error.
        max_repeats: Stop when the model asks again for a call that already gave the same result this many times in a
            row (``None``: never).
        on_limit: ``"raise"`` (default) or ``"return"`` the partial result when a limit above (or the context's
            budget) is reached between calls, or the budget cannot cover the next call. A budget that runs out
            *while* tools are running always raises.
        guards, approvals: Permission rules and the human decision for tool calls, as in ``ToolExecutor``.
        idempotency: Where side-effecting tool calls are claimed and remembered, as in ``ToolExecutor``.
        output_retries: With ``response_format``: how many times a final answer that does not fit the format is shown
            back to the model with the problem, so it can answer again (each try is a step). ``0``: raise at once.
        undo_on_failure: When a run fails, reverse the side effects it completed (newest first) with each tool's
            ``undo`` function before the error is raised. If an undo fails, ``CompensationError`` is raised instead,
            naming what still needs a person.

    Raises (from a run):
        MaxIterationsExceededError, LoopDetectedError, BudgetExceededError: A limit was reached (``on_limit="raise"``).
        ProviderError, FallbackExhaustedError, ...: A model call failed for good.
        ToolFatalError, ToolOutcomeUnknownError, ApprovalError ...: A tool failure that must not be shown to the model.

    Example:
        ```python
        import orqestra as oq


        @oq.tool
        def get_price(item: str) -> int:
            \"\"\"Today's price of an item at the market, in naira.\"\"\"
            return {"rice": 85000, "beans": 60000}.get(item.lower(), 0)


        shop = oq.ToolLoop(oq.LLM("openai:gpt-4o-mini"), [get_price], max_steps=5, max_cost_usd=0.05)
        result = shop.run("How much do 2 bags of rice and 1 bag of beans cost?")

        print(result.text)
        for done in result.executions:
            print(done.call.name, done.call.arguments, "->", done.result.content)
        ```
    """

    def __init__(
        self,
        llm: LLM,
        tools: ToolsLike | ToolExecutor,
        *,
        system: str | None = None,
        max_steps: int = 8,
        max_cost_usd: float | None = None,
        max_repeats: int | None = 3,
        on_limit: Literal["raise", "return"] = "raise",
        guards: Iterable[ToolGuard] = (),
        approvals: ApprovalHandler | None = None,
        idempotency: IdempotencyStore | None = None,
        undo_on_failure: bool = False,
        output_retries: int = 1,
        hosted: Sequence[ToolSpec] = (),
        on_round: Callable[[list[Message]], Awaitable[None]] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        if max_repeats is not None and max_repeats < 1:
            raise ValueError("max_repeats must be at least 1 (or None to turn the check off).")

        if max_cost_usd is not None and max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be positive.")

        if on_limit not in ("raise", "return"):
            raise ValueError("on_limit must be 'raise' or 'return'.")

        if output_retries < 0:
            raise ValueError("output_retries cannot be negative.")

        guards = list(guards)
        self.output_retries = output_retries

        if isinstance(tools, ToolExecutor):
            if guards or approvals is not None or idempotency is not None:
                raise ValueError("Pass guards, approvals and idempotency to your ToolExecutor, not to ToolLoop as well.")

            self.executor = tools
        else:
            self.executor = ToolExecutor(tools, hooks=llm.hooks, guards=guards, approvals=approvals, idempotency=idempotency)

        self.undo_on_failure = undo_on_failure

        self.llm = llm
        self.hosted = list(hosted)  # declared to the model, run by its provider (oq.hosted)
        self.on_round = on_round  # called with the messages after every finished round (durable runs save here)
        self.system = system
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.max_repeats = max_repeats
        self.on_limit = on_limit

    # ================================================================ public
    async def arun(self, prompt: PromptInput, *, context: RunContext | None = None, **options: Any) -> ToolLoopResult:
        """Run until the model answers (the async form of ``run``).

        Args:
            prompt: A string or a list of messages (for example ``[*result.messages, user("...")]``).
            context: The run this belongs to. Defaults to the active run, else a fresh one.
            **options: Passed to every ``llm.achat`` (``model``, ``temperature``, ``response_format``, ``reasoning`` ...).
                A ``tool_choice`` that forces a tool applies to the first call only; otherwise the model could never answer.

        Returns:
            The ``ToolLoopResult``: ``text``, ``parsed``, ``messages``, ``steps``, ``executions``, ``usage``,
            ``cost_usd`` and ``stop_reason``.

        Raises:
            The errors listed on the class.
        """
        stream = self._start(prompt, context, options, streaming=False)

        return await stream.collect()

    def run(self, prompt: PromptInput, *, context: RunContext | None = None, **options: Any) -> ToolLoopResult:
        """Run until the model answers (the synchronous form of ``arun``).

        Works in scripts, web handlers and Jupyter notebooks. Continue a conversation by passing the last
        result's messages back:

        Example:
            ```python
            first = shop.run("How much is a bag of rice?")
            second = shop.run([*first.messages, oq.user("And two bags of beans?")])
            print(second.text)
            ```
        """
        return run_sync(self.arun(prompt, context=context, **options))

    def astream(self, prompt: PromptInput, *, context: RunContext | None = None, **options: Any) -> ToolLoopStream:
        """Run and see the text as the model writes it, and each tool call as it finishes.

        After the loop, ``stream.result`` is the ``ToolLoopResult``. It takes the arguments of ``arun``.
        """
        return self._start(prompt, context, options, streaming=True)

    def stream(self, prompt: PromptInput, *, context: RunContext | None = None, **options: Any) -> SyncToolLoopStream:
        """Run and see progress as it happens (the synchronous form of ``astream``).

        Example:
            ```python
            stream = shop.stream("How much is a bag of beans?")
            for item in stream:
                if isinstance(item, oq.TextDelta):
                    print(item.text, end="")
            print(stream.result.cost_usd)
            ```
        """
        return SyncToolLoopStream(self.astream(prompt, context=context, **options))

    # ================================================================= setup
    def _start(self, prompt: PromptInput, context: RunContext | None, options: dict[str, Any], *, streaming: bool) -> ToolLoopStream:
        for name in ("tools", "stream"):
            if name in options:
                raise TypeError(f"'{name}' cannot be passed to a ToolLoop run: the loop sets it itself.")

        if isinstance(prompt, ChatRequest):
            raise TypeError("ToolLoop takes a prompt or messages, not a ChatRequest. Pass request.messages and the options by name.")

        given = context if context is not None else current_run_context()
        ctx = given if given is not None else self.llm.new_context()

        if self.max_cost_usd is not None:
            ctx = ctx.child()
            ctx.budget = Budget(max_cost_usd=self.max_cost_usd, name="tool_loop", parent=ctx.budget)

        state = _State()
        state.messages = coerce_messages(prompt)

        if self.system is not None:
            options.setdefault("system", self.system)

        return ToolLoopStream(self._run(ctx, state, options, streaming=streaming, owned=given is None), state)

    # =================================================================== run
    async def _run(
        self, ctx: RunContext, state: _State, options: dict[str, Any], *, streaming: bool, owned: bool
    ) -> AsyncGenerator[ToolLoopItem, None]:
        """``_rounds`` with the run's beginning and end: hooks always, events only when this run is the loop's own."""
        hooks = self.llm.hooks
        began = ctx.clock.monotonic()

        def emit(event: RunStarted | RunCompleted | RunFailed | RunCancelled | RunPaused) -> None:
            if owned:
                ctx.emit(event)

        # a run.start hook may be about to remove private data, so then the raw input is not announced
        raw_input = None if hooks is not None and hooks.names("run.start") else _input_text(state.messages)
        emit(RunStarted(name="tool_loop", kind="other", input_preview=preview(raw_input)))

        try:
            if hooks is not None:  # input guardrails live here: a block raises, a redaction rewrites the prompt
                state.messages = coerce_messages(await hooks.run_start(state.messages, ctx))

            rounds = self._rounds(ctx, state, options, streaming=streaming)

            async with contextlib.aclosing(rounds):
                async for item in rounds:
                    yield item

            result = state.result

            if result is None:  # pragma: no cover - _rounds always sets it or raises
                raise RuntimeError("The tool loop ended without a result.")

            if hooks is not None:
                replaced = await hooks.run_end(result, None, ctx)
                state.result = result = replaced if isinstance(replaced, ToolLoopResult) else result
        except Exception as exc:
            state.result = None

            if self.undo_on_failure and ctx.side_effects:
                await self._undo(ctx, exc)

            if hooks is not None:
                with contextlib.suppress(Exception):  # the run's own error is the one to report
                    await hooks.run_end(None, exc, ctx)

            if isinstance(exc, OperationCancelledError):
                emit(RunCancelled(reason=str(exc)))
            else:
                emit(RunFailed(error=ErrorInfo.from_exception(exc), usage=ctx.usage, duration_ms=_since(ctx, began)))

            raise
        except BaseException:  # the stream was closed early, or the task was cancelled
            emit(RunCancelled(reason="The run was stopped before it finished."))

            raise

        if result.stop_reason == "paused":
            emit(RunPaused(reason="Waiting for approval.", approval_id=result.pending[0].deferred.approval_id if result.pending[0].deferred else None))
            return

        emit(
            RunCompleted(
                output_preview=preview(result.text),
                usage=result.usage,
                iterations=len(result.steps),
                duration_ms=_since(ctx, began),
                finish_reason=result.response.finish_reason,
            )
        )

    async def _rounds(
        self, ctx: RunContext, state: _State, options: dict[str, Any], *, streaming: bool
    ) -> AsyncGenerator[ToolLoopItem, None]:
        specs = [*self.executor.specs(), *self.hosted]

        for number in range(1, self.max_steps + 1):
            if number > 1:
                if self._over_budget(ctx):
                    self._stop(ctx, state, "budget", ())
                    return

                if ToolChoice.coerce(options.get("tool_choice")).mode in ("required", "tool"):
                    options = {k: v for k, v in options.items() if k != "tool_choice"}

            ctx.begin_step()
            ctx.emit(StepStarted(step_type="llm", name="tool_loop", index=number))
            began = ctx.clock.monotonic()

            started_answer = False

            try:
                try:
                    if streaming:
                        events = self.llm.astream(list(state.messages), tools=specs, context=ctx, **options)

                        try:
                            async for event in events:
                                started_answer = True
                                yield event
                        finally:
                            await events.aclose()

                        response = events.response
                    else:
                        response = await self.llm.achat(list(state.messages), tools=specs, context=ctx, **options)
                except BudgetExceededError:
                    # the budget refused the call before it was sent: with on_limit="return", end with what we have
                    if self.on_limit == "return" and state.steps and not started_answer:
                        ctx.emit(StepCompleted(step_type="llm", name="tool_loop", duration_ms=_since(ctx, began)))
                        self._stop(ctx, state, "budget", ())
                        return

                    raise
                except StructuredOutputError as exc:
                    # the answer does not fit the format: show the model the problem and let it answer again
                    if exc.response is None or state.output_retries >= self.output_retries or number >= self.max_steps:
                        raise

                    state.output_retries += 1
                    state.messages.append(exc.response.message)
                    state.messages.append(user(_format_problem(exc, options.get("response_format"))))
                    state.steps.append(ToolLoopStep(number, exc.response, ()))
                    ctx.emit(StepCompleted(step_type="llm", name="tool_loop", duration_ms=_since(ctx, began)))
                    continue

                self._require_price(ctx, response)
                state.messages.append(response.message)
                calls = response.tool_calls
                signature = tuple(f"{c.name}:{_canonical(c.arguments)}" for c in calls)
                executions: list[ToolExecution] = []
                reason = self._stop_reason(ctx, state, number, signature)

                if reason is None:
                    executions = await self.executor.execute_many(calls, ctx)
                    state.messages.extend(execution.message for execution in executions if execution.deferred is None)
                    state.seen(signature, executions)
                    state.pending = [execution for execution in executions if execution.deferred is not None]

                    if state.pending:
                        reason = "paused"  # a call waits for a human: stop here, the caller saves and resumes later
                    elif any(execution.ends_run for execution in executions):
                        reason = "tool"
            except Exception as exc:
                ctx.emit(StepFailed(step_type="llm", name="tool_loop", error=ErrorInfo.from_exception(exc), duration_ms=_since(ctx, began)))

                raise

            state.steps.append(ToolLoopStep(number, response, tuple(executions)))
            ctx.emit(StepCompleted(step_type="llm", name="tool_loop", duration_ms=_since(ctx, began)))

            if self.on_round is not None and reason != "paused":
                await self.on_round(list(state.messages))

            for execution in executions:
                yield execution

            if reason is not None:
                self._stop(ctx, state, reason, () if reason in ("tool", "paused") else calls)  # these steps ran their calls
                return

    # ================================================================ limits
    async def _undo(self, ctx: RunContext, error: Exception) -> None:
        """Reverse the failed run's side effects. A failed undo replaces ``error`` with a ``CompensationError``."""
        try:
            report = await self.executor.undo(ctx)
        except CompensationError as failure:
            raise failure from error

        if report.undone:
            error.add_note(f"Undone because the run failed: {', '.join(e.tool_name for e in report.undone)}.")

        if report.skipped:
            error.add_note(f"Not undone (no undo function): {', '.join(e.tool_name for e in report.skipped)}.")

    @staticmethod
    def _over_budget(ctx: RunContext) -> bool:
        return ctx.budget is not None and ctx.budget.exceeded() is not None

    def _require_price(self, ctx: RunContext, response: ChatResponse) -> None:
        """A cost limit on a model without a price would never trigger: say so instead of ignoring it."""
        if self.max_cost_usd is not None and ctx.budget is not None and ctx.budget.unpriced_calls:
            raise ConfigurationError(
                f"max_cost_usd cannot be checked: the price of {response.provider}:{response.model} is unknown. "
                "Give its Model input_cost_per_mtok and output_cost_per_mtok, or remove max_cost_usd."
            )

    def _stop_reason(self, ctx: RunContext, state: _State, number: int, signature: tuple[str, ...]) -> StopReason | None:
        """Why the run ends after this model call, or ``None`` to run the tools and go on."""
        if not signature:
            return "final"

        if self.max_repeats is not None and signature == state.last_calls and state.repeats >= self.max_repeats:
            return "repeated_calls"

        if self._over_budget(ctx):
            return "budget"

        return "max_steps" if number >= self.max_steps else None

    def _stop(self, ctx: RunContext, state: _State, reason: StopReason, pending: Sequence[ToolCall]) -> None:
        """End the run: store the result, or raise when a limit was reached and ``on_limit="raise"``."""
        if reason not in ("final", "tool", "paused") and self.on_limit == "raise":
            if reason == "budget" and ctx.budget is not None:
                ctx.budget.check()  # raises BudgetExceededError, naming the limit

            if reason == "repeated_calls":
                raise LoopDetectedError(tool_names=[call.name for call in pending], repeats=state.repeats)

            raise MaxIterationsExceededError(max_iterations=self.max_steps)

        if pending:  # answer the calls that will not run, so the history stays valid to send again
            for call in pending:
                note = ToolResult.error(call.id, f"Not run: the run stopped at its limit ({reason}).")
                state.messages.append(note.to_message(name=call.name))

        state.result = ToolLoopResult(list(state.messages), tuple(state.steps), reason, ctx.run_id, tuple(state.pending))

    def __repr__(self) -> str:
        return f"ToolLoop({self.llm!r}, tools={self.executor.tools.names()}, max_steps={self.max_steps})"


def _format_problem(error: StructuredOutputError, target: Any) -> str:
    """What the model is told when its answer does not fit: the problem, and the JSON schema it must follow."""
    problem = str(error).strip()[:600]
    text = f"Your last answer does not fit the required format ({problem}). Reply again with only the answer in that format, nothing else."

    try:
        from orqestra.core.typed_output import is_structured_type, structured_schema

        if target is not None and is_structured_type(target):
            schema = json.dumps(structured_schema(target), ensure_ascii=False)
            text += f" It must be JSON matching this schema: {schema[:3000]}"
    except Exception:  # noqa: BLE001, S110 - the schema is a hint; the problem alone is still useful
        pass

    return text


def _since(ctx: RunContext, began: float) -> float:
    return max(0.0, (ctx.clock.monotonic() - began) * 1000.0)
