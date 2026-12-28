"""``oq.Agent``: a model with instructions, tools, limits and memory, that you describe once and run anywhere.

    agent = oq.Agent(
        "openai:gpt-4o-mini",
        name="support",
        instructions="You help customers of a Lagos shop. Use the tools for facts. Be brief.",
        tools=[find_order, refund],
        max_cost_usd=0.05,
    )
    result = agent.run("Where is ORD-1001?")            # or: await agent.arun(...), await agent(...)
    result.output                                       # the answer (typed when output_type is set)

Everything an agent does goes through the pieces underneath: ``LLM`` (routing, retry, fallback, hooks, budgets
reserved before each call) and ``ToolExecutor`` (validation, guards, approvals, timeouts, never-twice side effects).
The agent adds what a whole application needs:

* **Typed answers**: ``output_type=Order`` makes ``result.output`` an ``Order``, validated.
* **Memory**: ``session="customer-42"`` continues a conversation across runs and restarts (``session_store``), and
  ``history=oq.History(max_turns=20)`` keeps what the model sees small.
* **Teams**: ``handoffs=[billing]`` lets the agent pass the conversation to a specialist; ``billing.as_tool()`` lets
  it ask one and keep control. Limits stop agents handing work back and forth forever.
* **MCP**: ``tools=[oq.mcp.stdio("npx", [...])]`` gives it any MCP server's tools.
* **Guardrails**: ``input_guardrails`` check what comes in, ``output_guardrails`` what goes out.
* **Your own state**: ``deps=`` on a run reaches every tool as ``ctx.deps`` and is never sent to the model.

An agent is configuration: it keeps nothing between runs except its connections (MCP servers) and its idempotency
record, so one agent can serve many runs at once.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, cast

from pydantic import BaseModel
from typing_extensions import TypeVar

from orqestra.agents.durable import DecisionLike, RunInfo, RunStatus, SavedRun, decision_of, list_runs
from orqestra.agents.loop import AgentItem, Resume, RunOptions, RunState, execute, scope_of
from orqestra.agents.result import AgentResult
from orqestra.agents.session import History
from orqestra.core.context import RunContext, ToolCallContext, current_run_context
from orqestra.core.errors import (
    ApprovalNotFoundError,
    ConfigurationError,
    RunNotFoundError,
    RunStateError,
    ToolArgumentsError,
    ToolDefinitionError,
)
from orqestra.core.events import TextDelta
from orqestra.core.hooks import HookManager
from orqestra.core.protocols import (
    ApprovalHandler,
    Checkpointer,
    Guardrail,
    IdempotencyStore,
    SessionStore,
    Tool,
    ToolContext,
    ToolSource,
    ensure_implements,
)
from orqestra.core.stores import InMemorySessionStore, default_idempotency_store
from orqestra.core.typed_output import structured_schema, validate_structured
from orqestra.core.types import ToolSpec
from orqestra.hosted import HostedTool
from orqestra.llm.client import LLM
from orqestra.llm.streaming import run_sync
from orqestra.tools.decorator import ToolPolicy, ensure_tool
from orqestra.tools.guards import ToolGuard
from orqestra.tools.output import ToolOutput
from orqestra.tools.registry import Toolbox

__all__ = ["Agent", "AgentStream", "Handoff", "SyncAgentStream", "handoff"]

OutputT = TypeVar("OutputT", default=str)
DepsT = TypeVar("DepsT", default=Any)
Instructions = str | Callable[[RunContext], str | Awaitable[str]] | Callable[[], str | Awaitable[str]]
"""Text, or a function of the run (``lambda ctx: f"Today is {date.today()}. ..."``), sync or async."""

_SLUG = re.compile(r"[^a-zA-Z0-9_-]+")


def _slug(name: str) -> str:
    return _SLUG.sub("_", name.strip()).strip("_")[:48] or "agent"


# ============================================================================
# HANDOFFS
# ============================================================================


@dataclass(frozen=True)
class Handoff:
    """How one agent may hand the conversation to another. Build it with ``oq.handoff(...)``, or just list the agent.

    Attributes:
        agent: The agent that takes over.
        tool_name: The tool the model calls to hand over (default ``transfer_to_<agent name>``).
        description: When to hand over, for the model (default: the target's ``description``).
        history: ``"full"``: the target sees the whole conversation (default). ``"none"``: it sees only the payload.
        input_type: What the model must pass (a Pydantic model or other type), validated before the handover.
            Default: the target's ``input_type``; without one, an optional ``reason``.
    """

    agent: Agent[Any]
    tool_name: str = ""
    description: str | None = None
    history: Literal["full", "none"] = "full"
    input_type: Any = None

    def __post_init__(self) -> None:
        if self.history not in ("full", "none"):
            raise ValueError("A handoff's history must be 'full' or 'none'.")

    @property
    def name(self) -> str:
        return self.tool_name or f"transfer_to_{_slug(self.agent.name)}"

    @property
    def payload_type(self) -> Any:
        return self.input_type if self.input_type is not None else self.agent.input_type

    def tool(self) -> _HandoffTool:
        return _HandoffTool(self)

    def parse(self, arguments: Mapping[str, Any]) -> Any:
        """The validated payload of a handoff call.

        Raises:
            ToolArgumentsError: The payload does not fit ``payload_type``.
        """
        target = self.payload_type

        if target is None:
            reason = arguments.get("reason")

            return {"reason": reason} if reason else None

        try:
            return validate_structured(target, dict(arguments))
        except Exception as exc:  # pydantic.ValidationError or a missing wrapper
            raise ToolArgumentsError(
                f"The handoff to '{self.agent.name}' needs {getattr(target, '__name__', target)}: {exc}",
                tool_name=self.name,
                raw_error=exc,
            ) from exc


def handoff(
    agent: Agent[Any],
    *,
    tool_name: str | None = None,
    description: str | None = None,
    history: Literal["full", "none"] = "full",
    input_type: Any = None,
) -> Handoff:
    """Let an agent pass the conversation to ``agent``, with options.

    Listing an agent in ``handoffs=[...]`` is enough for most teams. Use ``handoff`` to change how the
    handover looks to the model, what the target sees, or to make the model hand over a checked object.

    Args:
        agent: The agent that takes over.
        tool_name: The tool the model calls to hand over (default ``transfer_to_<agent name>``).
        description: When to hand over, for the model (default: the target's ``description``).
        history: ``"full"`` (default): the target sees the whole conversation. ``"none"``: only the payload.
        input_type: What the model must pass when it hands over (a Pydantic model), checked before the
            handover happens. Default: the target's ``input_type``.

    Returns:
        A ``Handoff``, for ``handoffs=[...]``.

    Example:
        ```python
        from pydantic import BaseModel

        import orqestra as oq


        class RefundCase(BaseModel):
            order_id: str
            reason: str


        refunds = oq.Agent(name="refunds", description="Refund requests.", instructions="Handle the refund case you are given.")
        desk = oq.Agent(
            "openai:gpt-4o-mini",
            name="front_desk",
            instructions="Hand refund requests to the refunds agent.",
            handoffs=[oq.handoff(refunds, input_type=RefundCase, history="none")],
        )
        result = desk.run("My order ORD-7 arrived broken, I want my money back.")
        print(result.path)   # ('front_desk', 'refunds')
        ```
    """
    return Handoff(agent, tool_name or "", description, history, input_type)


class _HandoffTool:
    """The tool the model calls to hand over. Its success ends the agent's segment (``ends_run``)."""

    def __init__(self, handoff: Handoff) -> None:
        self.handoff = handoff
        self.policy = ToolPolicy(ends_run=True)
        target = handoff.agent
        description = handoff.description or target.description or f"Hand the conversation to the {target.name} agent."

        if handoff.payload_type is not None:
            parameters = structured_schema(handoff.payload_type)
        else:
            parameters = {
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "Why you hand over, and what the next agent should know."}},
            }

        self._spec = ToolSpec(name=handoff.name, description=description, parameters=parameters)

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    async def invoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
        self.handoff.parse(arguments)  # a bad payload goes back to the model as an error it can fix

        return f"Transferred to {self.handoff.agent.name}."


# ============================================================================
# AGENT AS A TOOL
# ============================================================================


class _AgentTool:
    """An agent the model can ask, keeping control: the agent runs on its own conversation and its answer comes back."""

    def __init__(self, agent: Agent[Any], name: str | None, description: str | None, timeout: float | None) -> None:
        self.agent = agent
        self.policy = ToolPolicy(timeout=timeout)
        description = description or agent.description or f"Ask the {agent.name} agent."

        if agent.input_type is not None:
            parameters = structured_schema(agent.input_type)
        else:
            parameters = {
                "type": "object",
                "properties": {"input": {"type": "string", "description": "What to ask or tell the agent, with all it needs to know."}},
                "required": ["input"],
            }

        self._spec = ToolSpec(name=name or _slug(agent.name), description=description, parameters=parameters)

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    async def invoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
        parent = context.run if isinstance(context, ToolCallContext) else current_run_context()

        if self.agent.input_type is not None:
            try:
                prompt: Any = validate_structured(self.agent.input_type, dict(arguments))
            except Exception as exc:
                raise ToolArgumentsError(f"Agent '{self.agent.name}' needs {self.agent.input_type}: {exc}", tool_name=self._spec.name, raw_error=exc) from exc
        else:
            prompt = str(arguments.get("input") or "").strip()

            if not prompt:
                raise ToolArgumentsError(f"Tell the '{self.agent.name}' agent what to do in 'input'.", tool_name=self._spec.name)

        scope = scope_of(parent)
        result = await self.agent.arun(prompt, context=parent, _inherit_llm=scope.llm if scope is not None else None)

        if scope is not None:
            scope.sub_usage.append(result.usage)

        answer = result.output if isinstance(result.output, BaseModel) else result.text

        # The sub-agent's sources travel up, so the caller's result cites them too.
        return ToolOutput(answer, sources=result.citations) if result.citations else answer


# ============================================================================
# STREAMS
# ============================================================================


class AgentStream(Generic[OutputT]):
    """An agent run as it happens: text as the model writes it, each tool call as it finishes, and each handoff.

    >>> stream = agent.astream("Where is ORD-1001?")
    >>> async for text in stream.text():
    ...     print(text, end="")
    >>> stream.result.output
    """

    def __init__(self, items: Any, state: RunState) -> None:
        self._items = items
        self._state = state

    def __aiter__(self) -> AgentStream[OutputT]:
        return self

    async def __anext__(self) -> AgentItem:
        return cast("AgentItem", await self._items.__anext__())

    @property
    def result(self) -> AgentResult[OutputT]:
        """The complete result, once the stream has been read to the end."""
        if self._state.result is None:
            raise RuntimeError("The stream has not finished: read it to the end (or call collect()) before using .result.")

        return cast("AgentResult[OutputT]", self._state.result)

    async def text(self) -> AsyncIterator[str]:
        """Only the text pieces."""
        async for item in self:
            if isinstance(item, TextDelta):
                yield item.text

    async def collect(self) -> AgentResult[OutputT]:
        async for _ in self:
            pass

        return self.result

    async def aclose(self) -> None:
        """Stop the run early."""
        await self._items.aclose()


class SyncAgentStream(Generic[OutputT]):
    """Synchronous view of an ``AgentStream`` (``for item in agent.stream(...)``)."""

    def __init__(self, inner: AgentStream[OutputT]) -> None:
        self._inner = inner

    def __iter__(self) -> Iterator[AgentItem]:
        return self

    def __next__(self) -> AgentItem:
        try:
            return run_sync(self._inner.__anext__())
        except StopAsyncIteration:
            raise StopIteration from None

    @property
    def result(self) -> AgentResult[OutputT]:
        return self._inner.result

    def text(self) -> Iterator[str]:
        for item in self:
            if isinstance(item, TextDelta):
                yield item.text

    def collect(self) -> AgentResult[OutputT]:
        for _ in self:
            pass

        return self.result

    def close(self) -> None:
        run_sync(self._inner.aclose())


# ============================================================================
# AGENT
# ============================================================================


class Agent(Generic[OutputT, DepsT]):
    """A model with instructions, tools and limits, that works until it has an answer.

    An agent calls its model, runs the tools the model asks for, gives the results back, and repeats until the
    model answers or a limit stops it. Describe an agent once and run it as often as you like: it holds no
    state between runs, so one agent can serve many customers at the same time.

    What a run gets without extra code:

    - **Limits that hold**: rounds, cost (reserved before each call), repeated tool calls, and time.
    - **Safe tools**: arguments checked against the function's types, approvals before risky calls, and a
      side-effecting tool (a payment) that never runs twice.
    - **Typed answers**: with ``output_type``, ``result.output`` is a checked object, and a wrong answer is
      shown to the model so it can fix it.
    - **Conversations**: ``session=...`` continues a stored conversation; ``history`` decides how much of it
      the model sees.
    - **Teams**: ``handoffs`` pass the conversation to a specialist; ``agent.as_tool()`` asks one and keeps
      control.
    - **Durable runs**: with a ``checkpointer``, a run that needs a person's approval pauses, and
      ``resume`` continues it later, in any process.
    - **Events**: every model call, tool call, approval and handoff, for live views and traces.

    Run it with ``run`` (or ``await agent.arun(...)``), ``stream`` to show progress as it happens, ``batch`` for
    many inputs, and ``resume`` for a saved run. Each returns an ``AgentResult``.

    Args:
        model: ``"provider:model"``, a list of them (tried in order when one fails), or an ``LLM`` you configured.
            ``None`` for an agent that only works for another one (it then uses that agent's model).
        name: Shown in events, results and handoff tools.
        description: What it is good at. The model of another agent reads it to decide on a handoff or a call.
        instructions: The system prompt: text, or a function of the run (sync or async) returning text.
        tools: ``@oq.tool`` functions, plain functions, ``Tool`` objects, MCP servers and other tool sources, and
            agents turned into tools with ``agent.as_tool()``.
        handoffs: Agents (or ``oq.handoff(...)``) this agent may pass the conversation to. A list you may append to
            later, so two agents can point at each other.
        output_type: The answer's type (a Pydantic model, ``list[str]``, ...). ``result.output`` is validated into it.
        input_type: What a run, a handoff or a call as a tool must pass in (a Pydantic model).
        deps_type: The type of ``deps`` every run must be given (``deps_type=ShopDeps``). Checked when a run starts,
            and it types ``deps=`` for your editor; tools read it as ``ctx: oq.ToolContext[ShopDeps]``.
        model_settings: Options for every model call (``temperature``, ``max_tokens``, ``reasoning``, ``tool_choice``).
        max_rounds: Most model calls this agent makes in one run.
        max_cost_usd: Most a run may spend, across every agent it hands to or calls. Reserved before each call, so
            never exceeded. Needs models with a known price.
        max_repeats: Stop when the model repeats the same tool calls with the same results this many times.
        output_retries: With ``output_type``: how many times an answer that does not fit the type is shown back to the
            model with the problem, so it can answer again.
        on_limit: ``"raise"`` (default) or ``"return"`` the partial result when a limit stops the run.
        session_store: Where conversations are kept (``session=...`` on a run). Default: in this process's memory.
        history: How much of a stored conversation the model sees (``oq.History(max_turns=20)``). Default: all of it.
        input_guardrails: Check the run's input before any model call; a block raises ``GuardrailViolationError``.
        output_guardrails: Check the answer before it is returned or stored.
        guards: Permission rules for tool calls (``oq.DenyTools``, ``oq.CallLimit`` ...).
        approvals: Who decides on tools that need approval. Without one, such calls are denied.
        idempotency: Where side-effecting tool calls are remembered (default: this process's memory). A shared store
            makes "never twice" hold across processes.
        undo_on_failure: When a run fails, reverse its side effects with each tool's ``undo``.
        tool_timeout: Seconds a tool may run when it sets no timeout of its own.
        max_handoffs: Most handoffs in one run.
        max_visits: Most times one agent may take over in one run (stops A to B to A to B ...).
        hooks: Hooks for the ``LLM`` built from ``model`` (give an ``LLM`` with its own hooks otherwise).
        checkpointer: Makes runs durable (``oq.stores.SQLiteCheckpointer``): the run is saved after every round, so
            ``agent.resume(run_id)`` continues it after a crash; and a tool needing approval pauses the run
            (``result.paused``) until ``agent.resume(run_id, approvals={...})``. Pair it with a durable
            ``idempotency`` store so a side-effecting tool never runs twice across a crash.

    Raises:
        ConfigurationError: An option is invalid or two options conflict (raised here, before any run).

    Example:
        ```python
        import orqestra as oq


        @oq.tool
        def find_order(order_id: str) -> dict:
            \"\"\"Look up an order: the item, what the customer paid, and where it is.\"\"\"
            return {"item": "blender", "paid_ngn": 25000, "status": "in transit"}


        agent = oq.Agent(
            "openai:gpt-4o-mini",
            name="support",
            instructions="You help customers of a Lagos shop. Use the tools for facts. Be brief.",
            tools=[find_order],
            max_cost_usd=0.05,
        )

        result = agent.run("Where is ORD-1001?")
        print(result.output)     # the answer
        print(result.cost_usd)   # every model call of the run
        print(result)            # one line per step: each model call, tool call and result
        ```

        A typed answer:

        ```python
        from pydantic import BaseModel


        class Ticket(BaseModel):
            topic: str
            urgent: bool


        triage = oq.Agent("openai:gpt-4o-mini", output_type=Ticket)
        ticket = triage.run("My blender arrived broken and I need it for a party tonight!").output
        print(ticket.topic, ticket.urgent)
        ```

        A conversation that continues, even after a restart:

        ```python
        assistant = oq.Agent(
            "openai:gpt-4o-mini",
            session_store=oq.stores.SQLiteSessionStore("chats.db"),
            history=oq.History(max_turns=20),
        )
        assistant.run("My name is Amaka and I sell shoes.", session="whatsapp:+234800000000")
        print(assistant.run("What do I sell?", session="whatsapp:+234800000000").output)
        ```
    """

    def __init__(
        self,
        model: str | Sequence[str] | LLM | None = None,
        *,
        name: str = "agent",
        description: str | None = None,
        instructions: Instructions | None = None,
        tools: Iterable[Any] = (),
        handoffs: Iterable[Agent[Any] | Handoff] = (),
        output_type: type[OutputT] | None = None,
        input_type: Any = None,
        deps_type: type[DepsT] | None = None,
        model_settings: Mapping[str, Any] | None = None,
        max_rounds: int = 10,
        max_cost_usd: float | None = None,
        max_repeats: int | None = 3,
        output_retries: int = 1,
        on_limit: Literal["raise", "return"] = "raise",
        session_store: SessionStore | None = None,
        history: History | None = None,
        input_guardrails: Iterable[Guardrail] = (),
        output_guardrails: Iterable[Guardrail] = (),
        guards: Iterable[ToolGuard] = (),
        approvals: ApprovalHandler | None = None,
        idempotency: IdempotencyStore | None = None,
        undo_on_failure: bool = False,
        tool_timeout: float | None = 60.0,
        max_handoffs: int = 10,
        max_visits: int = 3,
        hooks: HookManager | None = None,
        checkpointer: Checkpointer | None = None,
    ) -> None:
        if checkpointer is not None:
            ensure_implements(checkpointer, Checkpointer, label="checkpointer")

        if not name or not name.strip():
            raise ValueError("An agent needs a name.")

        for label, value, least in (("max_rounds", max_rounds, 1), ("max_handoffs", max_handoffs, 0), ("max_visits", max_visits, 1)):
            if value < least:
                raise ValueError(f"{label} must be at least {least}.")

        if max_cost_usd is not None and max_cost_usd <= 0:
            raise ValueError("max_cost_usd must be positive.")

        if max_repeats is not None and max_repeats < 1:
            raise ValueError("max_repeats must be at least 1 (or None to turn the check off).")

        if output_retries < 0:
            raise ValueError("output_retries cannot be negative.")

        if on_limit not in ("raise", "return"):
            raise ValueError("on_limit must be 'raise' or 'return'.")

        if isinstance(model, LLM):
            if hooks is not None:
                raise ValueError("Give the hooks to your LLM (oq.LLM(..., hooks=hooks)), not to the Agent as well.")

            self.llm: LLM | None = model
            self._owns_llm = False
        elif isinstance(model, str):
            self.llm, self._owns_llm = LLM(model, hooks=hooks), True
        elif model is not None:
            self.llm, self._owns_llm = LLM(models=list(model), hooks=hooks), True
        else:
            self.llm, self._owns_llm = None, False

        self.name = name.strip()
        self.description = description
        self.instructions = instructions
        self.tools: list[Any] = list(tools)
        self.handoffs: list[Agent[Any] | Handoff] = list(handoffs)
        self.output_type = output_type
        self.deps_type = deps_type
        self.input_type = input_type
        self.model_settings: dict[str, Any] = dict(model_settings or {})
        self.max_rounds = max_rounds
        self.max_cost_usd = max_cost_usd
        self.max_repeats = max_repeats
        self.output_retries = output_retries
        self.on_limit: Literal["raise", "return"] = on_limit
        self.session_store: SessionStore = session_store if session_store is not None else InMemorySessionStore()
        self.history = history
        self.input_guardrails = list(input_guardrails)
        self.output_guardrails = list(output_guardrails)
        self.guards = list(guards)
        self.approvals = approvals
        self.idempotency: IdempotencyStore = idempotency if idempotency is not None else default_idempotency_store()
        self.undo_on_failure = undo_on_failure
        self.tool_timeout = tool_timeout
        self.max_handoffs = max_handoffs
        self.max_visits = max_visits

        for option in ("tools", "stream", "response_format", "system"):
            if option in self.model_settings:
                raise ValueError(f"'{option}' cannot be a model setting: the agent sets it ({self._where(option)}).")

        self.checkpointer = checkpointer
        self._handoff_map()  # name clashes are reported now, not in the middle of a run
        self._check_tool_names()

    @staticmethod
    def _where(option: str) -> str:
        return {"tools": "use tools=", "response_format": "use output_type=", "system": "use instructions="}.get(option, "use agent.stream()")

    # ================================================================ running
    async def arun(
        self,
        input: Any,
        *,
        session: str | None = None,
        deps: DepsT | None = None,
        context: RunContext | None = None,
        run_id: str | None = None,
        timeout: float | None = None,
        _inherit_llm: LLM | None = None,
        **model_settings: Any,
    ) -> AgentResult[OutputT]:
        """Run the agent until it answers (the async form of ``run``).

        Args:
            input: Text, a list of messages (to continue a conversation without a session), or an ``input_type``
                object.
            session: Continue this conversation (loaded from ``session_store``, saved after the run).
            deps: Your application's objects for this run (``ctx.deps`` in tools, and in instructions).
            context: The run this is part of (its budget, deadline and events). Default: the active run, if any.
            run_id: Id for a new run (default: generated).
            timeout: Seconds the run may take.
            **model_settings: Options for every model call of this run, over the agent's ``model_settings``.

        Raises:
            BudgetExceededError, MaxIterationsExceededError, LoopDetectedError: A limit was reached (``on_limit="raise"``).
            HandoffError: The agents handed the conversation around too often.
            GuardrailViolationError: An input or output guardrail blocked.
            ProviderError, ToolOutcomeUnknownError, ...: As for ``LLM`` and ``ToolLoop``.

        Returns:
            The ``AgentResult``: ``output``, ``text``, ``messages``, ``steps``, ``usage``, ``cost_usd``,
            ``citations``, ``path`` and ``stop_reason``.

        Example:
            ```python
            import asyncio

            import orqestra as oq


            async def main() -> None:
                agent = oq.Agent("openai:gpt-4o-mini", instructions="Answer in one sentence.")
                results = await asyncio.gather(agent.arun("Say hello in Igbo."), agent.arun("Say hello in Hausa."))
                for result in results:
                    print(result.output)


            asyncio.run(main())
            ```
        """
        stream = self._stream(input, session, deps, context, run_id, timeout, model_settings, _inherit_llm, streaming=False)

        return await stream.collect()

    async def aresume(
        self,
        run_id: str,
        approvals: Mapping[str, DecisionLike] | None = None,
        *,
        deps: DepsT | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> AgentResult[OutputT]:
        """Continue a saved run: one that paused for approval, or one a crash or restart cut short.

        Args:
            run_id: The run (``result.run_id``, or the ``run_id=`` you gave ``run``).
            approvals: For a paused run, a decision for every pending approval, by ``approval_id``: ``True`` or
                ``"approved"``, ``False`` or ``"rejected"``, or an ``oq.ApprovalDecision`` (``"modified"`` runs the
                tool with changed arguments). A declined call is not run; the model is told.
            deps: Your objects for this part of the run (they are not saved).

        Raises:
            RunNotFoundError: The checkpointer has no such run.
            RunStateError: The run already completed or failed, or belongs to another agent.
            ApprovalNotFoundError: A pending approval has no decision, or a decision names no pending approval.
            ConfigurationError: The agent has no ``checkpointer``.

        Returns:
            The ``AgentResult`` of the whole run, the part before the pause included.

        Example:
            ```python
            import orqestra as oq


            @oq.tool(side_effects=True, needs_approval=True)
            def pay(name: str, amount_ngn: int) -> str:
                \"\"\"Send money to someone.\"\"\"
                return f"paid {name} NGN {amount_ngn}"


            agent = oq.Agent(
                "openai:gpt-4o-mini",
                tools=[pay],
                checkpointer=oq.stores.SQLiteCheckpointer("runs.db"),
                idempotency=oq.stores.SQLiteIdempotencyStore("runs.db"),
            )

            result = agent.run("Pay Ada NGN 5,000.", run_id="pay-ada")
            if result.paused:
                waiting = result.pending_approvals[0]
                print(waiting.tool_name, waiting.arguments)   # pay {'name': 'Ada', 'amount_ngn': 5000}

                # Hours or days later, in any process that opens the same database:
                done = agent.resume("pay-ada", approvals={waiting.approval_id: True})
                print(done.output)
            ```
        """
        if self.checkpointer is None:
            raise ConfigurationError(f"Agent '{self.name}' has no checkpointer, so it has no saved runs to resume.")

        checkpoint = await self.checkpointer.get(run_id)

        if checkpoint is None:
            raise RunNotFoundError(f"No saved run '{run_id}' in {self.checkpointer!r}.", run_id=run_id)

        saved = SavedRun.from_checkpoint(checkpoint)

        if saved.agent != self.name:
            raise RunStateError(f"Run '{run_id}' belongs to agent '{saved.agent}', not '{self.name}'.", run_id=run_id, status=saved.status)

        if saved.status in ("completed", "failed"):
            raise RunStateError(run_id=run_id, status=saved.status, expected=("paused", "running"))

        given = dict(approvals or {})
        waiting = {item.approval_id: item for item in saved.pending}
        missing = [f"{key} ({item.tool_name})" for key, item in waiting.items() if key not in given]
        unknown = [key for key in given if key not in waiting]

        if missing:
            raise ApprovalNotFoundError(f"Run '{run_id}' waits for a decision on: {', '.join(missing)}.", run_id=run_id, approval_id=missing[0].split(" ")[0])

        if unknown:
            raise ApprovalNotFoundError(f"Run '{run_id}' has no pending approval {unknown[0]!r}.", run_id=run_id, approval_id=unknown[0])

        options = RunOptions(
            session=saved.session_id, deps=deps, run_id=run_id, timeout=timeout, model_settings=model_settings,
            resume=Resume(saved, {key: decision_of(value) for key, value in given.items()}),
        )
        state = RunState()

        stream: AgentStream[OutputT] = AgentStream(execute(self, None, options, state, streaming=False), state)

        return await stream.collect()

    def resume(
        self,
        run_id: str,
        approvals: Mapping[str, DecisionLike] | None = None,
        *,
        deps: DepsT | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> AgentResult[OutputT]:
        """Continue a saved run (the synchronous form of ``aresume``, which has the details and an example)."""
        return run_sync(self.aresume(run_id, approvals, deps=deps, timeout=timeout, **model_settings))

    async def aruns(self, *, status: RunStatus | None = None, limit: int = 100) -> list[RunInfo]:
        """This agent's saved runs, newest first.

        Args:
            status: Only runs in this state: ``"paused"`` (waiting for a person), ``"running"`` (cut short by a
                crash, so ``resume`` can finish them), ``"completed"`` or ``"failed"``.
            limit: The most runs returned.

        Returns:
            A ``RunInfo`` for each run: its id, status, the approvals it waits for, and when it was saved. An
            agent without a ``checkpointer`` has none.
        """
        if self.checkpointer is None:
            return []

        return [run for run in await list_runs(self.checkpointer, status=status, limit=limit) if run.agent == self.name]

    def runs(self, *, status: RunStatus | None = None, limit: int = 100) -> list[RunInfo]:
        """This agent's saved runs, newest first (the synchronous form of ``aruns``).

        Example:
            ```python
            for run in agent.runs(status="paused"):
                print(run.run_id, run.updated_at)
            ```
        """
        return run_sync(self.aruns(status=status, limit=limit))

    def run(
        self,
        input: Any,
        *,
        session: str | None = None,
        deps: DepsT | None = None,
        context: RunContext | None = None,
        run_id: str | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> AgentResult[OutputT]:
        """Run the agent until it answers (the synchronous form of ``arun``).

        Works in scripts, web handlers and Jupyter notebooks. The arguments, return value and errors are those
        of ``arun``.

        Example:
            ```python
            from dataclasses import dataclass

            import orqestra as oq


            @dataclass
            class Customer:
                name: str
                phone: str


            @oq.tool
            def my_orders(ctx: oq.ToolContext[Customer]) -> list[str]:
                \"\"\"The signed-in customer's recent orders.\"\"\"
                return ["ORD-1001: blender, in transit"] if ctx.deps.phone else []


            agent = oq.Agent(
                "openai:gpt-4o-mini",
                instructions=lambda ctx: f"You are helping {ctx.deps.name}. Be brief.",
                tools=[my_orders],
                deps_type=Customer,
            )
            result = agent.run("What did I order?", deps=Customer("Amaka", "+234800000000"), temperature=0)
            print(result.output)
            ```
        """
        return run_sync(self.arun(input, session=session, deps=deps, context=context, run_id=run_id, timeout=timeout, **model_settings))

    async def ainvoke(
        self,
        input: Any,
        *,
        session: str | None = None,
        deps: DepsT | None = None,
        context: RunContext | None = None,
        run_id: str | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> AgentResult[OutputT]:
        """Run the agent until it answers. The same as ``arun``, under the name chains use."""
        return await self.arun(input, session=session, deps=deps, context=context, run_id=run_id, timeout=timeout, **model_settings)

    def invoke(
        self,
        input: Any,
        *,
        session: str | None = None,
        deps: DepsT | None = None,
        context: RunContext | None = None,
        run_id: str | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> AgentResult[OutputT]:
        """Run the agent until it answers. The same as ``run``, under the name chains use."""
        return self.run(input, session=session, deps=deps, context=context, run_id=run_id, timeout=timeout, **model_settings)

    def __call__(
        self,
        input: Any,
        *,
        session: str | None = None,
        deps: DepsT | None = None,
        context: RunContext | None = None,
        run_id: str | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> Awaitable[AgentResult[OutputT]]:
        """``await agent("...")`` is ``await agent.arun("...")``."""
        return self.arun(input, session=session, deps=deps, context=context, run_id=run_id, timeout=timeout, **model_settings)

    def astream(
        self,
        input: Any,
        *,
        session: str | None = None,
        deps: DepsT | None = None,
        context: RunContext | None = None,
        run_id: str | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> AgentStream[OutputT]:
        """Run the agent and see its progress as it happens (the async form of ``stream``).

        The stream gives ``TextDelta`` pieces as the model writes, each tool call as it finishes, and each
        handoff. After the loop, ``stream.result`` is the ``AgentResult``. It takes the arguments of ``arun``.

        Example:
            ```python
            stream = agent.astream("Where is ORD-1001?")
            async for item in stream:
                if isinstance(item, oq.TextDelta):
                    print(item.text, end="", flush=True)
            print(stream.result.cost_usd)
            ```
        """
        return self._stream(input, session, deps, context, run_id, timeout, model_settings, None, streaming=True)

    def stream(
        self,
        input: Any,
        *,
        session: str | None = None,
        deps: DepsT | None = None,
        context: RunContext | None = None,
        run_id: str | None = None,
        timeout: float | None = None,
        **model_settings: Any,
    ) -> SyncAgentStream[OutputT]:
        """Run the agent and see its progress as it happens (the synchronous form of ``astream``).

        Example:
            ```python
            stream = agent.stream("Where is ORD-1001?")
            for item in stream:
                if isinstance(item, oq.TextDelta):
                    print(item.text, end="", flush=True)
            print(stream.result.cost_usd)
            ```
        """
        return SyncAgentStream(self.astream(input, session=session, deps=deps, context=context, run_id=run_id, timeout=timeout, **model_settings))

    async def abatch(
        self,
        inputs: Sequence[Any],
        *,
        max_concurrency: int = 5,
        return_exceptions: bool = True,
        **options: Any,
    ) -> list[AgentResult[OutputT] | BaseException]:
        """Run many inputs, each its own run, ``max_concurrency`` at a time (the async form of ``batch``).

        Args:
            inputs: One input per run.
            max_concurrency: The most runs at the same time (default 5).
            return_exceptions: ``True`` (default): a failed input gives its exception in its place, and the
                others still run. ``False``: the first failure is raised.
            **options: The options of ``arun`` (``deps``, ``timeout``, model settings...), for every run.

        Returns:
            The results, in the order of ``inputs``.
        """
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1.")

        gate = asyncio.Semaphore(max_concurrency)

        async def one(item: Any) -> AgentResult[OutputT]:
            async with gate:
                return await self.arun(item, **options)

        results = await asyncio.gather(*(one(item) for item in inputs), return_exceptions=return_exceptions)

        for item in results:
            if isinstance(item, BaseException) and not isinstance(item, Exception):
                raise item  # cancellation and Ctrl-C are never swallowed

        return list(results)

    def batch(self, inputs: Sequence[Any], **options: Any) -> list[AgentResult[OutputT] | BaseException]:
        """Run many inputs, each its own run (the synchronous form of ``abatch``).

        Example:
            ```python
            results = agent.batch(["Where is ORD-1?", "Where is ORD-2?"], max_concurrency=5)
            for result in results:
                print(result if isinstance(result, Exception) else result.output)
            ```
        """
        return run_sync(self.abatch(inputs, **options))

    def _stream(
        self,
        input: Any,
        session: str | None,
        deps: Any,
        context: RunContext | None,
        run_id: str | None,
        timeout: float | None,
        model_settings: dict[str, Any],
        inherit: LLM | None,
        *,
        streaming: bool,
    ) -> AgentStream[OutputT]:
        for option in ("tools", "stream", "response_format", "system"):
            if option in model_settings:
                raise TypeError(f"'{option}' cannot be passed to an agent run: {self._where(option)}.")

        options = RunOptions(
            context=context, session=session, deps=deps, run_id=run_id, timeout=timeout, model_settings=model_settings, inherit_llm=inherit
        )
        state = RunState()

        return AgentStream(execute(self, input, options, state, streaming=streaming), state)

    # ================================================================ as a tool
    def as_tool(self, name: str | None = None, description: str | None = None, *, timeout: float | None = 300.0) -> Tool:
        """This agent as a tool another agent can call. The caller keeps control and gets the answer back.

        The agent runs on its own conversation (it does not see the caller's), inside the caller's run: same budget,
        deadline, cancellation and events. A typed answer comes back as JSON. A failure becomes an error result the
        calling model can read, except budget, deadline and cancellation, which stop the whole run.

        Args:
            name: The tool's name (default: the agent's name).
            description: When to call it (default: the agent's ``description``).
            timeout: Seconds the agent may take for one call.

        Returns:
            A ``Tool`` to put in another agent's ``tools``.

        Example:
            ```python
            translator = oq.Agent(
                name="yoruba_translator",
                description="Translates English into Yoruba.",
                instructions="Translate. Reply with the translation only.",
            )
            writer = oq.Agent(
                "openai:gpt-4o-mini",
                instructions="Write shop notices in English and Yoruba.",
                tools=[translator.as_tool()],
            )
            print(writer.run("A notice: we close early on Friday.").output)
            ```
        """
        return cast("Tool", _AgentTool(self, name, description, timeout))

    # ================================================================ internals
    def _handoff_map(self) -> dict[str, Handoff]:
        handoffs: dict[str, Handoff] = {}

        for item in self.handoffs:
            spec = item if isinstance(item, Handoff) else Handoff(item)

            if spec.name in handoffs:
                raise ToolDefinitionError(f"Agent '{self.name}' has two handoffs named '{spec.name}'. Give one a tool_name.")

            handoffs[spec.name] = spec

        return handoffs

    def _check_tool_names(self) -> None:
        """Two tools with one name fail now, naming both (tools from MCP servers are checked when they connect)."""
        seen: dict[str, Any] = {}

        for item in self.tools:
            if isinstance(item, HostedTool):  # the hosted tool or its fallback runs, never both
                found: list[tuple[str, Any]] = [(item.name, item)]
            elif isinstance(item, Agent):
                found = [(item.as_tool().spec.name, item)]
            elif isinstance(item, Toolbox):
                found = [(tool.spec.name, item) for tool in item]
            elif isinstance(item, ToolSource) and not isinstance(item, Tool):
                continue
            else:
                found = [(ensure_tool(item).spec.name, item)]

            for name, owner in found:
                if name in seen:
                    raise ToolDefinitionError(
                        f"Agent '{self.name}' has two tools named '{name}': {seen[name]!r} and {owner!r}. Rename one "
                        "(name=... on a tool, prefix=True on a bundle)."
                    )

                seen[name] = owner

    async def _collect_tools(self) -> tuple[list[Tool], dict[str, Handoff]]:
        """This run's tools: plain tools, the tools of each source (MCP servers connect here), and the handoff tools."""
        tools: list[Tool] = []

        for item in self.tools:
            if isinstance(item, HostedTool):
                tools.append(item)  # type: ignore[arg-type]  # resolved for the model's provider in the loop
            elif isinstance(item, Toolbox):
                tools.extend(item)
            elif isinstance(item, ToolSource) and not isinstance(item, Tool):
                tools.extend(await item.get_tools())
            elif isinstance(item, Agent):
                tools.append(item.as_tool())
            else:
                tools.append(ensure_tool(item))

        handoffs = self._handoff_map()
        names = {tool.spec.name for tool in tools}

        for name, spec in handoffs.items():
            if name in names:
                raise ToolDefinitionError(f"Agent '{self.name}': the handoff tool '{name}' has the same name as a tool.")

            tools.append(spec.tool())

        return tools, handoffs

    async def _system_prompt(self, ctx: RunContext, note: str | None) -> str | None:
        parts: list[str] = []
        instructions = self.instructions
        text: str | None

        if callable(instructions):
            takes_context = bool(inspect.signature(instructions).parameters)
            value: Any = instructions(ctx) if takes_context else instructions()  # type: ignore[call-arg]

            if inspect.isawaitable(value):
                value = await value

            text = None if value is None else str(value)
        else:
            text = instructions

        if text:
            parts.append(str(text))

        if note:
            parts.append(note)

        return "\n\n".join(parts) or None

    # ================================================================ lifecycle
    async def aclose(self) -> None:
        """Disconnect MCP servers and close the model client the agent created. Safe to call more than once."""
        for item in self.tools:
            closer = getattr(item, "aclose", None)

            if isinstance(item, ToolSource) and callable(closer):
                await closer()

        if self._owns_llm and self.llm is not None:
            await self.llm.aclose()

    def close(self) -> None:
        """Synchronous ``aclose``."""
        run_sync(self.aclose())

    async def __aenter__(self) -> Agent[OutputT]:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        model = self.llm.model if self.llm is not None else None
        extra = f", handoffs={[h.agent.name if isinstance(h, Handoff) else h.name for h in self.handoffs]}" if self.handoffs else ""

        return f"Agent({self.name!r}, model={model!r}, tools={len(self.tools)}{extra})"
