"""What an agent run returns: ``AgentResult``, with every step, the agents that ran, and what it cost."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Generic, Literal

from pydantic import BaseModel
from typing_extensions import TypeVar

from collections.abc import Sequence

from orqestra.agents.durable import PendingApproval
from orqestra.core.blocks import Citation, TextPart
from orqestra.core.events import preview
from orqestra.core.messages import Message, message_to_dict
from orqestra.core.typed_output import to_jsonable
from orqestra.core.types import Attempt, ChatResponse, RoutingDecision
from orqestra.core.usage import Usage
from orqestra.tools.executor import ToolExecution
from orqestra.tools.loop import StopReason

__all__ = ["AgentResult", "AgentStep", "HandoffRecord"]

OutputT = TypeVar("OutputT", default=str)


@dataclass(frozen=True, slots=True)
class AgentStep:
    """One model call and the tools it asked for.

    Attributes:
        agent: The agent that made the call.
        index: 1 for the run's first model call (counted across agents).
        response: What the model answered (its model, usage, cost, routing and attempts are on it).
        executions: The tool calls that ran, in the order the model asked for them.
    """

    agent: str
    index: int
    response: ChatResponse
    executions: tuple[ToolExecution, ...] = ()

    @property
    def cost_usd(self) -> float | None:
        return self.response.usage.cost_usd


@dataclass(frozen=True, slots=True)
class HandoffRecord:
    """One agent handing the conversation to another.

    Attributes:
        from_agent, to_agent: Who handed over, and to whom.
        payload: What was passed (validated against the target's ``input_type``; ``None`` when nothing was given).
        history: ``full`` (the target saw the whole conversation) or ``none`` (only the payload).
    """

    from_agent: str
    to_agent: str
    payload: Any = None
    history: Literal["full", "none"] = "full"


@dataclass(frozen=True, slots=True)
class AgentResult(Generic[OutputT]):
    """The outcome of one agent run.

    ``Agent.run`` returns one; so do ``resume``, ``stream.result`` and each item of ``batch``. Printing it shows
    one line per step: each model call, each tool call with its arguments and result, and the answer.

    Besides the attributes below, these properties are often useful: ``cost_usd`` (every model call, agents
    used as tools included), ``executions`` (every tool call), ``citations`` (the sources tools found),
    ``finished``, ``paused`` and ``pending_approvals`` (a durable run waiting for a person), ``last_agent``,
    ``attempts`` and ``reasoning``. ``to_dict()`` and ``to_json()`` give a JSON-safe summary that never
    includes system prompts.

    Attributes:
        output: The answer: an instance of the last agent's ``output_type``, or the text when it has none.
        text: The answer as text (the JSON of a typed answer).
        messages: The whole conversation after this run, without system prompts. Pass it back to continue:
            ``agent.run([*result.messages, oq.user("...")])``, or use a session.
        new_messages: The messages this run added (what a session stores).
        steps: Every model call with its tool calls, across all agents, in order.
        path: The agents that ran, in order (one name when there was no handoff).
        handoffs: Each handoff, with its payload.
        stop_reason: ``final`` (answered), ``tool`` (a tool that ends the run answered), or the limit that stopped it.
        run_id: The id on every event of this run.
        session_id: The session it continued, if any.
        usage: Tokens and cost of every model call, including those of agents used as tools.
        trace_id: The trace this run belongs to (its events and spans carry it).

    Example:
        ```python
        result = agent.run("Where is ORD-1001?")

        print(result.output, result.stop_reason)   # the answer, and "final" when the model answered
        print(result.cost_usd, result.usage.total_tokens)
        for call in result.executions:
            print(call.call.name, call.result.content)

        follow_up = agent.run([*result.messages, oq.user("When will it arrive?")])
        ```
    """

    output: OutputT
    text: str
    messages: list[Message]
    new_messages: list[Message]
    steps: tuple[AgentStep, ...]
    path: tuple[str, ...]
    handoffs: tuple[HandoffRecord, ...]
    stop_reason: StopReason
    run_id: str
    session_id: str | None = None
    usage: Usage = field(default_factory=Usage)
    trace_id: str | None = None
    status: Literal["completed", "paused"] = "completed"
    pending_approvals: tuple[PendingApproval, ...] = ()

    @property
    def paused(self) -> bool:
        """The run waits for a person (``pending_approvals``); continue it with ``agent.resume(run_id, approvals=...)``."""
        return self.status == "paused"

    @property
    def routing(self) -> list[RoutingDecision]:
        """Why each model call went to the model it did (one entry per call that was routed)."""
        return [step.response.routing for step in self.steps if step.response.routing is not None]

    @property
    def attempts(self) -> list[Attempt]:
        """Every attempt behind the model calls, failed ones (retries, fallbacks) included, with their reasons."""
        return [attempt for step in self.steps for attempt in step.response.attempts]

    @property
    def reasoning(self) -> str:
        """The readable reasoning of the model calls, where the provider shows it (token counts are in ``usage``)."""
        return "\n\n".join(text for step in self.steps if (text := step.response.message.reasoning))

    @property
    def cost_usd(self) -> float | None:
        """What the model calls cost (``None`` when a price is unknown; never a made-up zero)."""
        return self.usage.cost_usd

    @property
    def finished(self) -> bool:
        """The agent answered (no limit stopped it)."""
        return self.stop_reason in ("final", "tool")

    @property
    def last_agent(self) -> str:
        """The agent that gave the answer."""
        return self.path[-1]

    @property
    def response(self) -> ChatResponse | None:
        """The last model response (``None`` if the run made no model call)."""
        return self.steps[-1].response if self.steps else None

    @property
    def executions(self) -> list[ToolExecution]:
        """Every tool call that ran, across all steps."""
        return [execution for step in self.steps for execution in step.executions]

    @property
    def citations(self) -> list[Citation]:
        """The sources tools reported (pages read, search results), in the order they came, each URL once.

        Includes the sources of agents used as tools (a tool reports sources by returning ``oq.tools.ToolOutput``) and
        those the provider cited in its answers (hosted web search, grounding).
        """
        cited = [
            citation
            for step in self.steps
            for part in step.response.message.content
            if isinstance(part, TextPart)
            for citation in part.citations
        ]

        return collect_citations(self.executions, also=cited)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe summary (the conversation is included; system prompts never are)."""
        output = self.output.model_dump(mode="json") if isinstance(self.output, BaseModel) else to_jsonable(self.output)

        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "stop_reason": self.stop_reason,
            "path": list(self.path),
            "citations": [citation.model_dump(exclude_none=True, exclude_defaults=True) for citation in self.citations],
            "output": output,
            "text": self.text,
            "handoffs": [
                {"from_agent": h.from_agent, "to_agent": h.to_agent, "payload": to_jsonable(h.payload), "history": h.history}
                for h in self.handoffs
            ],
            "steps": [
                {
                    "agent": step.agent,
                    "index": step.index,
                    "model": f"{step.response.provider}:{step.response.model}",
                    "cost_usd": step.cost_usd,
                    "tools": [
                        {
                            "name": e.call.name,
                            "arguments": to_jsonable(e.call.arguments),
                            "result": preview(e.result.content, 500),
                            "is_error": e.is_error,
                            "duration_ms": e.duration_ms,
                            "attempts": e.attempts,
                        }
                        for e in step.executions
                    ],
                }
                for step in self.steps
            ],
            "usage": self.usage.to_dict(mode="json", exclude_defaults=True),
            "cost_usd": self.cost_usd,
            "messages": [message_to_dict(m) for m in self.messages],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def __repr__(self) -> str:
        cost = "unknown cost" if self.cost_usd is None else f"${self.cost_usd:.6f}"
        route = " -> ".join(self.path)
        tools = len(self.executions)
        lines = [f"AgentResult({self.stop_reason}, {route}, {len(self.steps)} steps, {tools} tool calls, {cost})"]

        for step in self.steps:
            lines.append(f"  {step.index}. [{step.agent}] {step.response.provider}/{step.response.model}")

            for execution in step.executions:
                status = "ERROR " if execution.is_error else ""
                lines.append(
                    f"       {execution.call.name}({preview(execution.call.arguments, 80)}) -> {status}"
                    f"{preview(execution.result.content, 80)}  [{execution.duration_ms:.0f} ms]"
                )

        lines.append(f"  output: {preview(self.text, 200)!r}")

        return "\n".join(lines)


def collect_citations(executions: list[ToolExecution], *, also: Sequence[Citation] = ()) -> list[Citation]:
    """Sources from successful tool results (then ``also``), each URL (or title, when there is no URL) once, first
    seen first."""
    found: list[Citation] = []
    seen: set[str] = set()
    reported = [Citation.model_validate(raw) for e in executions if not e.result.is_error for raw in e.result.metadata.get("sources", ())]

    for citation in [*reported, *also]:
        key = citation.url or citation.title or ""

        if key and key not in seen:
            seen.add(key)
            found.append(citation)

    return found
