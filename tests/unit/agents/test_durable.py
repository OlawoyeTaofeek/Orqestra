"""Durable runs: pause for a person and resume later (in another process), and resume after a crash."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import orqestra as oq
from orqestra.agents.durable import list_runs
from orqestra.core.events import RunPaused, RunResumed
from orqestra.core.protocols import Checkpoint
from orqestra.testing import FakeProvider, Reply


class Ledger:
    """What the tools did, to check nothing ran twice."""

    def __init__(self) -> None:
        self.paid: list[tuple[str, int]] = []


def make(replies: list[Any], db: Path, ledger: Ledger, *, checkpointer: Any = None) -> tuple[oq.Agent[str], FakeProvider]:
    """An agent as a fresh process would build it: new LLM, new tools, the same database file."""
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))
    llm = oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())

    @oq.tool(needs_approval=True, side_effects=True)
    def pay(to: str, amount_ngn: int) -> str:
        """Send money."""
        ledger.paid.append((to, amount_ngn))
        return f"Paid NGN {amount_ngn:,} to {to}."

    @oq.tool
    def balance() -> str:
        """The wallet balance."""
        return "NGN 120,000"

    agent = oq.Agent(
        llm,
        name="treasurer",
        tools=[pay, balance],
        checkpointer=checkpointer if checkpointer is not None else oq.stores.SQLiteCheckpointer(db),
        idempotency=oq.stores.SQLiteIdempotencyStore(db),
    )

    return agent, fake


# ------------------------------------------------------------- approvals


def test_a_run_pauses_for_approval_and_another_process_resumes_it(tmp_path: Path) -> None:
    db, ledger = tmp_path / "runs.db", Ledger()
    first, _ = make([Reply.tool("balance"), Reply.tool("pay", to="Ada", amount_ngn=5000)], db, ledger)

    with first.llm.bus.record() as log:  # type: ignore[union-attr]
        paused = first.run("Pay Ada NGN 5,000 if we can afford it.", run_id="pay-ada")

    assert paused.paused and paused.output is None and paused.stop_reason == "paused" and ledger.paid == []
    [waiting] = paused.pending_approvals
    assert waiting.tool_name == "pay" and waiting.arguments == {"to": "Ada", "amount_ngn": 5000} and waiting.agent == "treasurer"
    assert any(isinstance(e, RunPaused) and e.approval_id == waiting.approval_id for e in log.events)
    assert [run.status for run in first.runs()] == ["paused"] and first.runs(status="paused")[0].pending[0].tool_name == "pay"

    # days later, in another process: a new agent, the same database
    second, fake = make(["Done: NGN 5,000 sent to Ada."], db, ledger)

    with second.llm.bus.record() as later:
        done = second.resume("pay-ada", approvals={waiting.approval_id: "approved"})

    assert done.status == "completed" and done.output == "Done: NGN 5,000 sent to Ada." and ledger.paid == [("Ada", 5000)]
    assert any(isinstance(e, RunResumed) for e in later.events)
    sent = fake.requests[0].messages  # the model saw the whole run: the prompt, both tool results, in call order
    assert "Paid NGN 5,000 to Ada." in str(sent[-1].content) and "NGN 120,000" in str(sent)
    assert done.cost_usd is not None and done.cost_usd > (paused.cost_usd or 0)  # the cost so far is included
    assert [run.status for run in second.runs()] == ["completed"]


def test_an_approved_call_that_ends_the_run_gives_the_answer_without_asking_the_model_again(tmp_path: Path) -> None:
    db = tmp_path / "runs.db"

    def build(replies: list[Any]) -> tuple[oq.Agent[str], FakeProvider]:
        fake = FakeProvider(replies)
        llm = oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())

        @oq.tool(needs_approval=True, side_effects=True, ends_run=True)
        def publish(text: str) -> str:
            """Publish, and finish."""
            return f"published: {text}"

        return oq.Agent(llm, name="writer", tools=[publish], checkpointer=oq.stores.SQLiteCheckpointer(db)), fake

    first, _ = build([Reply.tool("publish", text="hello")])
    waiting = first.run("Publish hello.", run_id="pub").pending_approvals[0]

    second, fake = build([])
    done = second.resume("pub", approvals={waiting.approval_id: True})

    assert done.status == "completed" and done.output == "published: hello" and done.stop_reason == "tool"
    assert fake.requests == [] and [run.status for run in second.runs()] == ["completed"]


def test_a_declined_call_is_not_run_and_the_model_is_told(tmp_path: Path) -> None:
    db, ledger = tmp_path / "runs.db", Ledger()
    first, _ = make([Reply.tool("pay", to="Ada", amount_ngn=900_000)], db, ledger)
    waiting = first.run("Pay Ada NGN 900,000.", run_id="big").pending_approvals[0]

    second, fake = make(["The payment was declined."], db, ledger)
    decision = oq.ApprovalDecision(decision="rejected", decided_by="finance@shop", reason="Over the daily limit.")
    done = second.resume("big", approvals={waiting.approval_id: decision})

    assert ledger.paid == [] and done.output == "The payment was declined."
    told = str(fake.requests[0].messages[-1].content)
    assert "declined" in told and "Over the daily limit." in told


def test_a_modified_approval_runs_with_the_new_arguments(tmp_path: Path) -> None:
    db, ledger = tmp_path / "runs.db", Ledger()
    first, _ = make([Reply.tool("pay", to="Ada", amount_ngn=50_000)], db, ledger)
    waiting = first.run("Pay Ada.", run_id="mod").pending_approvals[0]

    second, _ = make(["Paid a smaller amount."], db, ledger)
    second.resume("mod", approvals={waiting.approval_id: oq.ApprovalDecision(decision="modified", arguments={"to": "Ada", "amount_ngn": 5_000})})

    assert ledger.paid == [("Ada", 5_000)]


def test_resume_refuses_what_it_cannot_do(tmp_path: Path) -> None:
    db, ledger = tmp_path / "runs.db", Ledger()
    first, _ = make([Reply.tool("pay", to="Ada", amount_ngn=1), "ok"], db, ledger)
    waiting = first.run("Pay.", run_id="r1").pending_approvals[0]

    with pytest.raises(oq.errors.ApprovalNotFoundError, match="waits for a decision on"):
        first.resume("r1")

    with pytest.raises(oq.errors.ApprovalNotFoundError, match="no pending approval 'nope'"):
        first.resume("r1", approvals={waiting.approval_id: True, "nope": True})

    with pytest.raises(oq.errors.RunNotFoundError):
        first.resume("missing")

    first.resume("r1", approvals={waiting.approval_id: True})

    with pytest.raises(oq.errors.RunStateError, match="'completed'"):
        first.resume("r1")

    with pytest.raises(oq.errors.ConfigurationError, match="no checkpointer"):
        oq.Agent(first.llm, name="treasurer").resume("r1")

    from orqestra.agents.durable import decision_of

    with pytest.raises(ValueError, match="Not a decision"):
        decision_of("maybe")


def test_without_a_checkpointer_approvals_still_refuse_as_before() -> None:
    @oq.tool(needs_approval=True)
    def pay(amount: int) -> str:
        """Pay."""
        return "paid"

    fake = FakeProvider([Reply.tool("pay", amount=1), "I could not pay."])
    llm = oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())
    result = oq.Agent(llm, tools=[pay]).run("pay")

    assert not result.paused and result.output == "I could not pay."


def test_a_handler_can_defer_a_decision(tmp_path: Path) -> None:
    class Inbox:
        async def request(self, approval: Any) -> oq.ApprovalDecision:
            raise oq.errors.ApprovalDeferred("Sent to the finance inbox.")

    ledger = Ledger()
    agent, _ = make([Reply.tool("pay", to="Ada", amount_ngn=1)], tmp_path / "runs.db", ledger, checkpointer=oq.stores.InMemoryCheckpointer())
    agent.approvals = Inbox()

    assert agent.run("pay", run_id="d").paused


# -------------------------------------------------------------------- crash


class Crash(BaseException):
    """Stands for the process dying (power cut, kill -9): no exception handler runs."""


class CrashingCheckpointer(oq.stores.SQLiteCheckpointer):
    """Dies while saving the ``die_on``-th checkpoint."""

    def __init__(self, path: Path, die_on: int) -> None:
        super().__init__(path)
        self.saves, self.die_on = 0, die_on

    async def put(self, checkpoint: Checkpoint) -> None:
        self.saves += 1

        if self.saves == self.die_on:
            raise Crash

        await super().put(checkpoint)


def test_after_a_crash_resume_continues_from_the_last_finished_round(tmp_path: Path) -> None:
    db, ledger = tmp_path / "runs.db", Ledger()
    # saves: 1 = start, 2 = after round 1 (balance), 3 = after round 2: the process dies there
    first, _ = make([Reply.tool("balance"), Reply.tool("balance"), "never"], db, ledger, checkpointer=CrashingCheckpointer(db, die_on=3))

    with pytest.raises(Crash):
        first.run("Check the balance twice.", run_id="crashy")

    assert [run.status for run in list_runs_sync(db)] == ["running"]

    second, fake = make(["The balance is NGN 120,000."], db, ledger)
    done = second.resume("crashy")

    assert done.output == "The balance is NGN 120,000."
    seen = fake.requests[0].messages  # round 1's result was saved; round 2 is what the crash cut short
    assert sum("NGN 120,000" in str(message.content) for message in seen) == 1


def test_a_payment_is_not_made_twice_when_a_crash_hits_right_after_it(tmp_path: Path) -> None:
    db, ledger = tmp_path / "runs.db", Ledger()

    class Approve:
        async def request(self, approval: Any) -> oq.ApprovalDecision:
            return oq.ApprovalDecision(decision="approved")

    # saves: 1 = start, 2 = after the round that paid: the process dies before it is saved
    first, _ = make([Reply.tool("pay", to="Ada", amount_ngn=5000), "never"], db, ledger, checkpointer=CrashingCheckpointer(db, die_on=2))
    first.approvals = Approve()

    with pytest.raises(Crash):
        first.run("Pay Ada.", run_id="pay-once")

    assert ledger.paid == [("Ada", 5000)]

    # the resumed run makes the same call again (the model call is repeated); the journal answers it
    second, _ = make([Reply.tool("pay", to="Ada", amount_ngn=5000), "Paid."], db, ledger)
    second.approvals = Approve()
    done = second.resume("pay-once")

    assert done.output == "Paid." and ledger.paid == [("Ada", 5000)]  # once


def list_runs_sync(db: Path) -> list[Any]:
    from orqestra.llm.streaming import run_sync

    return run_sync(list_runs(oq.stores.SQLiteCheckpointer(db)))
