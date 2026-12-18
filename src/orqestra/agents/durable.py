"""Durable runs: an agent with a ``checkpointer`` saves its run after every round, so it can

* survive a crash or a restart: ``agent.resume(run_id)`` continues from the last finished round;
* wait days for a person: a tool that needs approval pauses the run (``result.paused``) instead of holding the
  process open; ``agent.resume(run_id, approvals={approval_id: "approved"})`` continues with the decision, from any
  process that can reach the checkpointer.

What a resume can repeat: after a crash, the model call of the round that was cut short is made again (it costs
again). A side-effecting tool (``side_effects=True``) is not run twice when its ``idempotency`` store is shared and
durable (``oq.stores.SQLiteIdempotencyStore``): the repeat finds the first call's record.

The saved state is JSON: messages (as ``message_to_dict``), the agent speaking, pending approvals and the usage so
far. Each save is a new ``Checkpoint`` in the run's thread (``thread_id`` = the run id), so ``history`` shows the run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from orqestra.core.blocks import ToolCall
from orqestra.core.ids import new_id
from orqestra.core.messages import Message, message_to_dict, messages_from_dicts
from orqestra.core.models import OrqestraModel
from orqestra.core.protocols import ApprovalDecision, Checkpoint, Checkpointer
from orqestra.core.usage import Usage

__all__ = ["PendingApproval", "RunInfo", "RunStatus", "SavedRun", "decision_of", "list_runs"]

RunStatus = Literal["running", "paused", "completed", "failed"]


class PendingApproval(OrqestraModel):
    """A tool call waiting for a person's decision. Decide with ``agent.resume(run_id, approvals={approval_id: ...})``."""

    approval_id: str
    agent: str
    call: ToolCall
    reason: str | None = None
    requested_at: datetime

    @property
    def tool_name(self) -> str:
        return self.call.name

    @property
    def arguments(self) -> dict[str, Any]:
        return dict(self.call.arguments)


class SavedRun(OrqestraModel):
    """A run as its checkpointer holds it."""

    run_id: str
    agent: str
    active_agent: str
    status: RunStatus
    messages: list[Message] = Field(default_factory=list)  # what the speaking agent's next model call sees
    transcript: list[Message] = Field(default_factory=list)  # the whole run so far
    shown_before: int = 0  # how many transcript messages came from an earlier session
    pending: list[PendingApproval] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    rounds: int = 0
    step: int = 0  # the run's step count when saved (tool idempotency keys use it)
    input: str | None = None
    output: str | None = None
    error: str | None = None
    session_id: str | None = None
    path: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_checkpoint(self, *, parent_id: str | None = None) -> Checkpoint:
        state = self.model_dump(mode="json", exclude={"messages", "transcript"})
        state["messages"] = [message_to_dict(message) for message in self.messages]
        state["transcript"] = [message_to_dict(message) for message in self.transcript]

        return Checkpoint(
            id=new_id("ckpt"), thread_id=self.run_id, run_id=self.run_id, step=self.rounds, state=state, parent_id=parent_id,
            created_at=self.updated_at,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: Checkpoint) -> SavedRun:
        state = dict(checkpoint.state)
        messages = messages_from_dicts(state.pop("messages", []))
        transcript = messages_from_dicts(state.pop("transcript", []))

        return cls.model_validate({**state, "messages": messages, "transcript": transcript})


class RunInfo(OrqestraModel):
    """A saved run at a glance (``oq.agents.list_runs``)."""

    run_id: str
    agent: str
    status: RunStatus
    pending: list[PendingApproval]
    input: str | None
    output: str | None
    error: str | None
    cost_usd: float | None
    rounds: int
    updated_at: datetime


async def list_runs(checkpointer: Checkpointer, *, status: RunStatus | None = None, limit: int = 100) -> list[RunInfo]:
    """The runs a checkpointer holds, most recently saved first (``status="paused"``: the ones waiting for a person).

    Needs a checkpointer that can list its threads (``threads()``: the SQLite and in-memory ones can).
    """
    lister = getattr(checkpointer, "threads", None)

    if lister is None:
        raise TypeError(f"{type(checkpointer).__name__} cannot list its runs (it has no threads() method).")

    found: list[RunInfo] = []

    for checkpoint in await lister(limit=limit):
        try:
            saved = SavedRun.from_checkpoint(checkpoint)
        except Exception:  # noqa: BLE001, S112 - a thread that is not an agent run (another use of the checkpointer)
            continue

        if status is None or saved.status == status:
            found.append(
                RunInfo(
                    run_id=saved.run_id, agent=saved.agent, status=saved.status, pending=saved.pending, input=saved.input,
                    output=saved.output, error=saved.error, cost_usd=saved.usage.cost_usd, rounds=saved.rounds,
                    updated_at=saved.updated_at,
                )
            )

    return found


DecisionLike = ApprovalDecision | bool | str


def decision_of(value: DecisionLike) -> ApprovalDecision:
    """``True`` / ``"approved"`` approve, ``False`` / ``"rejected"`` decline; an ``ApprovalDecision`` is kept."""
    if isinstance(value, ApprovalDecision):
        return value

    if value is True or value in ("approved", "approve", "yes"):
        return ApprovalDecision(decision="approved", decided_at=datetime.now(UTC))

    if value is False or value in ("rejected", "reject", "no", "declined"):
        return ApprovalDecision(decision="rejected", decided_at=datetime.now(UTC))

    raise ValueError(f"Not a decision: {value!r}. Use True/False, 'approved'/'rejected', or oq.ApprovalDecision(...).")


def order_tool_results(messages: list[Message], calls: Sequence[ToolCall], results: Mapping[str, Message]) -> list[Message]:
    """``messages`` (ending with the model's tool calls and some results) completed with ``results``, every result in
    the order the model asked for the calls."""
    ids = [call.id for call in calls]
    cut = len(messages)

    while cut > 0 and getattr(messages[cut - 1], "tool_call_id", None) in ids:
        cut -= 1

    present = {getattr(message, "tool_call_id", None): message for message in messages[cut:]}
    present.update(results)

    return [*messages[:cut], *(present[call_id] for call_id in ids if call_id in present)]
