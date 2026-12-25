"""Side-effecting tools: claimed before they run, never repeated, checked when in doubt, undoable."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any, TypeVar

import httpx2
import pytest

import orqestra as oq
from orqestra.core.events import EventBus
from orqestra.core.protocols import IdempotencyStore
from orqestra.stores import InMemoryIdempotencyStore, SQLiteIdempotencyStore
from orqestra.testing import FakeClock, FakeProvider, Reply
from orqestra.tools import Outcome, SideEffect, ToolExecutor

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def make_ctx(**kw: Any) -> tuple[oq.RunContext, list[Any]]:
    bus = EventBus()
    seen: list[Any] = []
    bus.subscribe(seen.append)
    kw.setdefault("clock", FakeClock())

    return oq.RunContext(bus=bus, **kw), seen


def call(name: str, /, **arguments: Any) -> oq.ToolCall:
    return oq.ToolCall(name=name, arguments=arguments)


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[IdempotencyStore]:
    if request.param == "memory":
        yield InMemoryIdempotencyStore()
    else:
        sqlite = SQLiteIdempotencyStore(tmp_path / "state.db")
        yield sqlite
        sqlite.close()


class Gateway:
    """A pretend payment provider: remembers charges by idempotency key, and can lose its reply."""

    def __init__(self) -> None:
        self.charges: dict[str, int] = {}
        self.calls = 0
        self.drop_reply_after_charging = 0  # how many of the next calls charge, then lose the reply
        self.fail_before_charging = 0  # how many of the next calls fail without charging (connection refused)

    def charge(self, key: str, amount: int) -> str:
        self.calls += 1

        if self.fail_before_charging:
            self.fail_before_charging -= 1
            raise httpx2.ConnectError("connection refused")

        self.charges.setdefault(key, amount)

        if self.drop_reply_after_charging:
            self.drop_reply_after_charging -= 1
            raise httpx2.ReadError("connection reset after the request was sent")

        return f"paid {amount}"

    def find(self, effect: SideEffect) -> Outcome:
        if effect.idempotency_key in self.charges:
            return Outcome.done(f"paid {self.charges[effect.idempotency_key]}", reason="found at the gateway")

        return Outcome.not_done("no such charge at the gateway")


def payment_tool(gateway: Gateway, **options: Any) -> Any:
    keys: list[str] = []

    @oq.tool(side_effects=True, **options)
    def pay(order_id: str, amount: int, ctx: oq.ToolContext) -> str:
        """Charge the customer."""
        keys.append(ctx.idempotency_key)
        return gateway.charge(ctx.idempotency_key, amount)

    pay.keys = keys  # type: ignore[attr-defined]

    return pay


def outcome_events(seen: list[Any]) -> list[tuple[str, str]]:
    return [(e.outcome, e.source) for e in seen if isinstance(e, oq.events.ToolOutcomeChecked)]


# ============================================================================
# THE HAPPY PATH AND REPEATS
# ============================================================================


def test_a_completed_action_is_given_back_and_not_repeated(store: IdempotencyStore) -> None:
    gateway = Gateway()
    pay = payment_tool(gateway)
    executor = ToolExecutor([pay], idempotency=store)
    ctx, seen = make_ctx()

    first = run(executor.execute(call("pay", order_id="A1", amount=500), ctx))
    again = run(executor.execute(call("pay", order_id="A1", amount=500), ctx))  # the same call of the same step: a repeat

    assert first.result.content == again.result.content == "paid 500"
    assert gateway.calls == 1 and again.cached and again.attempts == 0
    assert outcome_events(seen) == [("done", "store")]
    assert [e.tool_name for e in ctx.side_effects] == ["pay"]  # the repeat did nothing, so there is one action to undo


def test_a_business_key_makes_the_action_happen_once_across_runs(store: IdempotencyStore) -> None:
    gateway = Gateway()
    pay = payment_tool(gateway, idempotency_key=lambda args: f"order:{args['order_id']}")
    executor = ToolExecutor([pay], idempotency=store)

    one = run(executor.execute(call("pay", order_id="A1", amount=500), make_ctx()[0]))
    two = run(executor.execute(call("pay", order_id="A1", amount=500), make_ctx()[0]))  # another run, same order
    other = run(executor.execute(call("pay", order_id="B2", amount=700), make_ctx()[0]))

    assert gateway.calls == 2 and two.cached and one.result.content == two.result.content
    assert other.result.content == "paid 700"
    assert pay.keys == ["pay:order:A1", "pay:order:B2"]


def test_the_same_action_asked_twice_at_once_runs_once_and_both_get_its_result(store: IdempotencyStore) -> None:
    gateway = Gateway()
    started: list[int] = []

    @oq.tool(side_effects=True, idempotency_key=lambda a: a["order_id"])
    async def pay(order_id: str, amount: int, ctx: oq.ToolContext) -> str:
        """Charge."""
        started.append(1)
        await asyncio.sleep(0.05)  # slow enough that the twin arrives while it runs
        return gateway.charge(ctx.idempotency_key, amount)

    calls = [call("pay", order_id="A1", amount=500), call("pay", order_id="A1", amount=500)]
    outs = run(ToolExecutor([pay], idempotency=store).execute_many(calls, make_ctx()[0]))

    assert [o.result.content for o in outs] == ["paid 500", "paid 500"] and len(started) == 1
    assert sorted(o.cached for o in outs) == [False, True]  # which twin wins the claim is not fixed; one runs, one is given its result


def test_an_action_given_back_from_another_run_is_never_undone_by_this_one(store: IdempotencyStore) -> None:
    refunds: list[str] = []

    @oq.tool(side_effects=True, idempotency_key=lambda a: a["order_id"], undo=lambda effect: refunds.append(effect.idempotency_key))
    def pay(order_id: str) -> str:
        """Charge."""
        return "paid"

    executor = ToolExecutor([pay], idempotency=store)
    first, _ = make_ctx()
    second, _ = make_ctx()
    run(executor.execute(call("pay", order_id="A1"), first))
    run(executor.execute(call("pay", order_id="A1"), second))  # the second run only receives the first run's result

    assert run(executor.undo(second)).undone == () and refunds == []
    assert [e.tool_name for e in run(executor.undo(first)).undone] == ["pay"] and refunds == ["pay:A1"]


def test_the_key_is_the_same_on_a_repeat_so_the_provider_can_refuse_a_duplicate(store: IdempotencyStore) -> None:
    gateway = Gateway()
    gateway.drop_reply_after_charging = 1
    pay = payment_tool(gateway, check=lambda effect: Outcome.not_done("pretend the lookup found nothing"))
    executor = ToolExecutor([pay], idempotency=store)

    out = run(executor.execute(call("pay", order_id="A1", amount=500), make_ctx()[0]))

    assert out.result.content == "paid 500" and len(set(pay.keys)) == 1 and len(pay.keys) == 2
    assert len(gateway.charges) == 1  # the gateway saw the same key twice and charged once


# ============================================================================
# UNCERTAIN FAILURES
# ============================================================================


def test_a_lost_reply_is_checked_and_the_charge_is_found(store: IdempotencyStore) -> None:
    gateway = Gateway()
    gateway.drop_reply_after_charging = 1
    pay = payment_tool(gateway, check=gateway.find)
    executor = ToolExecutor([pay], idempotency=store)
    ctx, seen = make_ctx()

    out = run(executor.execute(call("pay", order_id="A1", amount=500), ctx))

    assert not out.is_error and out.result.content == "paid 500"
    assert gateway.calls == 1 and gateway.charges == {pay.keys[0]: 500}
    assert outcome_events(seen) == [("done", "check")]
    assert store.get(pay.keys[0]).status == "completed"  # type: ignore[union-attr]


def test_a_lost_request_is_checked_and_run_once_more_with_the_same_key(store: IdempotencyStore) -> None:
    gateway = Gateway()
    pay = payment_tool(gateway, check=lambda effect: Outcome.not_done())
    original = gateway.charge

    def lose_first(key: str, amount: int) -> str:
        if gateway.calls == 0:
            gateway.calls += 1
            raise httpx2.ReadTimeout("no reply")  # nothing was charged, but the tool cannot know that

        return original(key, amount)

    gateway.charge = lose_first  # type: ignore[method-assign]
    out = run(ToolExecutor([pay], idempotency=store).execute(call("pay", order_id="A1", amount=500), make_ctx()[0]))

    assert out.result.content == "paid 500" and len(gateway.charges) == 1
    assert pay.keys[0] == pay.keys[1]


def test_when_the_check_says_it_did_not_happen_twice_the_model_hears_the_failure(store: IdempotencyStore) -> None:
    @oq.tool(side_effects=True, check=lambda effect: Outcome.not_done())
    def pay(order_id: str) -> str:
        """Charge."""
        raise httpx2.ReadTimeout("no reply")

    executor = ToolExecutor([pay], idempotency=store)
    ctx, _ = make_ctx()
    out = run(executor.execute(call("pay", order_id="A1"), ctx))

    assert out.is_error and out.attempts == 1
    key = ctx.tool_context(call("pay", order_id="A1")).idempotency_key
    assert store.get(key) is None  # released: certainly not done, so it may run again later


@pytest.mark.parametrize(
    ("check", "reason"),
    [
        (None, "has no check function"),
        (lambda effect: Outcome.unknown("the gateway is down"), "the gateway is down"),
        (lambda effect: 1 / 0, "check failed: ZeroDivisionError"),
        (lambda effect: "yes", "returned str instead of an Outcome"),
    ],
    ids=["no-check", "unknown", "check-raises", "not-an-outcome"],
)
def test_when_nobody_can_tell_the_run_stops_and_names_the_key(store: IdempotencyStore, check: Any, reason: str) -> None:
    gateway = Gateway()
    gateway.drop_reply_after_charging = 1
    pay = payment_tool(gateway, **({"check": check} if check else {}))
    ctx, seen = make_ctx()

    with pytest.raises(oq.ToolOutcomeUnknownError, match=reason) as caught:
        run(ToolExecutor([pay], idempotency=store).execute(call("pay", order_id="A1", amount=500), ctx))

    assert caught.value.idempotency_key == pay.keys[0] and gateway.calls == 1
    assert store.get(pay.keys[0]).status == "started"  # type: ignore[union-attr]  # left for a person to resolve
    assert outcome_events(seen) == [("unknown", "check")]


def test_an_async_check_works(store: IdempotencyStore) -> None:
    gateway = Gateway()
    gateway.drop_reply_after_charging = 1

    async def find(effect: SideEffect) -> Outcome:
        await asyncio.sleep(0)
        return gateway.find(effect)

    out = run(ToolExecutor([payment_tool(gateway, check=find)], idempotency=store).execute(call("pay", order_id="A", amount=1), make_ctx()[0]))

    assert out.result.content == "paid 1"


def test_a_certain_failure_releases_the_key_so_the_model_may_try_again(store: IdempotencyStore) -> None:
    gateway = Gateway()
    gateway.fail_before_charging = 1
    pay = payment_tool(gateway)
    executor = ToolExecutor([pay], idempotency=store)
    ctx, _ = make_ctx()

    failed = run(executor.execute(call("pay", order_id="A1", amount=500), ctx))
    retried = run(executor.execute(call("pay", order_id="A1", amount=500), ctx))

    assert failed.is_error and not retried.is_error and gateway.calls == 2 and len(gateway.charges) == 1


# ============================================================================
# CLAIMS LEFT BY OTHER RUNS OR CRASHES
# ============================================================================


def test_an_action_in_progress_elsewhere_is_refused(store: IdempotencyStore) -> None:
    gateway = Gateway()
    pay = payment_tool(gateway, idempotency_key=lambda a: a["order_id"])
    store.claim("pay:A1", tool_name="pay", arguments={}, run_id="other-run")

    with pytest.raises(oq.ToolOutcomeUnknownError, match="already in progress"):
        run(ToolExecutor([pay], idempotency=store).execute(call("pay", order_id="A1", amount=5), make_ctx()[0]))

    assert gateway.calls == 0


@pytest.mark.parametrize(
    ("found", "expect_runs", "expect"),
    [(Outcome.done("paid 5"), 0, "paid 5"), (Outcome.not_done(), 1, "paid 5"), (None, 0, oq.ToolOutcomeUnknownError)],
    ids=["check-done", "check-not-done", "no-check"],
)
def test_a_claim_cut_off_by_a_crash_is_checked_not_repeated(store: IdempotencyStore, found: Outcome | None, expect_runs: int, expect: Any) -> None:
    gateway = Gateway()
    pay = payment_tool(gateway, idempotency_key=lambda a: a["order_id"], **({"check": lambda e: found} if found else {}))
    store.claim("pay:A1", tool_name="pay", arguments={}, run_id="crashed-run")
    executor = ToolExecutor([pay], idempotency=store, claim_lease=0)  # any old claim counts as cut off

    if isinstance(expect, type):
        with pytest.raises(expect):
            run(executor.execute(call("pay", order_id="A1", amount=5), make_ctx()[0]))
    else:
        assert run(executor.execute(call("pay", order_id="A1", amount=5), make_ctx()[0])).result.content == expect

    assert gateway.calls == expect_runs


def test_only_one_run_can_take_over_a_cut_off_claim(store: IdempotencyStore) -> None:
    store.claim("k", tool_name="pay", arguments={}, run_id="crashed")
    token = store.get("k").token  # type: ignore[union-attr]

    first = store.take_over("k", token=token, run_id="a")
    second = store.take_over("k", token=token, run_id="b")

    assert first is not None and first.run_id == "a" and second is None


def test_the_store_lists_what_still_needs_a_person(store: Any) -> None:
    store.claim("k1", tool_name="pay", arguments={"order": 1}, run_id="r")
    store.claim("k2", tool_name="pay", arguments={"order": 2}, run_id="r")
    store.complete("k2", {"tool_call_id": "c", "content": "ok"})

    assert [r.key for r in store.unresolved()] == ["k1"]

    store.release("k1")
    assert store.unresolved() == [] and store.get("k1") is None


def test_a_person_resolves_an_unknown_outcome_in_the_store(store: IdempotencyStore) -> None:
    gateway = Gateway()
    gateway.drop_reply_after_charging = 1
    pay = payment_tool(gateway)
    executor = ToolExecutor([pay], idempotency=store)
    ctx, _ = make_ctx()

    with pytest.raises(oq.ToolOutcomeUnknownError) as caught:
        run(executor.execute(call("pay", order_id="A1", amount=500), ctx))

    store.complete(caught.value.idempotency_key, {"tool_call_id": "x", "content": "paid 500 (confirmed by phone)"})
    out = run(executor.execute(call("pay", order_id="A1", amount=500), ctx))

    assert out.result.content == "paid 500 (confirmed by phone)" and gateway.calls == 1


def test_a_sqlite_record_survives_a_restart(tmp_path: Path) -> None:
    gateway = Gateway()
    pay = payment_tool(gateway, idempotency_key=lambda a: a["order_id"])
    first = SQLiteIdempotencyStore(tmp_path / "state.db")
    run(ToolExecutor([pay], idempotency=first).execute(call("pay", order_id="A1", amount=5), make_ctx()[0]))
    first.close()

    restarted = SQLiteIdempotencyStore(tmp_path / "state.db")
    out = run(ToolExecutor([pay], idempotency=restarted).execute(call("pay", order_id="A1", amount=5), make_ctx()[0]))

    assert out.cached and out.result.content == "paid 5" and gateway.calls == 1


def test_old_completed_records_are_forgotten_first() -> None:
    store = InMemoryIdempotencyStore(max_completed=2)

    for key in ("a", "b", "c"):
        store.claim(key, tool_name="t", arguments={}, run_id=None)
        store.complete(key, {"tool_call_id": "x", "content": key})

    store.claim("open", tool_name="t", arguments={}, run_id=None)

    assert store.get("a") is None and store.get("c") is not None and store.get("open") is not None


def test_record_times_come_from_the_store_clock() -> None:
    now = FakeClock().now()
    store = InMemoryIdempotencyStore(clock=lambda: now + timedelta(hours=1))
    store.claim("k", tool_name="t", arguments={}, run_id=None)

    assert store.get("k").started_at == now + timedelta(hours=1)  # type: ignore[union-attr]


# ============================================================================
# DECLARING SIDE EFFECTS
# ============================================================================


@pytest.mark.parametrize("option", ["check", "undo", "idempotency_key"])
def test_side_effect_options_need_side_effects(option: str) -> None:
    with pytest.raises(oq.errors.ToolDefinitionError, match="side_effects=True"):

        @oq.tool(**{option: lambda value: value})
        def work() -> str:
            """Work."""
            return "ok"


@pytest.mark.parametrize("make_key", [lambda a: "", lambda a: a["missing"]], ids=["empty", "raises"])
def test_a_broken_key_function_is_reported_before_the_tool_runs(make_key: Callable[[Any], str]) -> None:
    runs: list[int] = []

    @oq.tool(side_effects=True, idempotency_key=make_key)
    def work() -> str:
        """Work."""
        runs.append(1)
        return "ok"

    with pytest.raises(oq.errors.ToolDefinitionError, match="idempotency_key"):
        run(ToolExecutor([work]).execute(call("work"), make_ctx()[0]))

    assert runs == []


def test_tools_without_side_effects_are_not_recorded() -> None:
    @oq.tool
    def look(order_id: str) -> str:
        """Look."""
        return "fine"

    store = InMemoryIdempotencyStore()
    ctx, _ = make_ctx()
    run(ToolExecutor([look], idempotency=store).execute(call("look", order_id="A"), ctx))

    assert len(store) == 0 and ctx.side_effects == ()


# ============================================================================
# UNDO
# ============================================================================


def shop(log: list[str], *, refund_fails: bool = False) -> list[Any]:
    def refund(effect: SideEffect) -> None:
        if refund_fails:
            raise RuntimeError("refund API down")

        log.append(f"refund {effect.arguments['amount']} with {effect.undo_key.endswith(':undo')} for {effect.result}")

    async def cancel(effect: SideEffect) -> None:
        log.append(f"cancel {effect.result}")

    @oq.tool(side_effects=True, undo=refund)
    def charge(amount: int) -> str:
        """Charge."""
        return f"charge-{amount}"

    @oq.tool(side_effects=True, undo=cancel)
    def book(slot: str) -> str:
        """Book a delivery."""
        return f"booking-{slot}"

    @oq.tool(side_effects=True)
    def sms(text: str) -> str:
        """Send an SMS (cannot be unsent)."""
        return "sent"

    return [charge, book, sms]


def test_undo_reverses_completed_actions_newest_first() -> None:
    log: list[str] = []
    executor = ToolExecutor(shop(log))
    ctx, seen = make_ctx()

    for item in (call("charge", amount=500), call("sms", text="hi"), call("book", slot="9am")):
        run(executor.execute(item, ctx))

    report = run(executor.undo(ctx))

    assert log == ["cancel booking-9am", "refund 500 with True for charge-500"]
    assert [e.tool_name for e in report.undone] == ["book", "charge"] and [e.tool_name for e in report.skipped] == ["sms"]
    assert [e.tool_name for e in ctx.side_effects] == ["sms"] and report.ok
    assert [e.tool_name for e in seen if isinstance(e, oq.events.ToolUndone)] == ["book", "charge"]
    assert run(executor.undo(ctx)).undone == ()  # nothing is undone twice


def test_a_failed_undo_raises_and_names_what_needs_a_person() -> None:
    log: list[str] = []
    executor = ToolExecutor(shop(log, refund_fails=True))
    ctx, seen = make_ctx()
    run(executor.execute(call("charge", amount=500), ctx))
    run(executor.execute(call("book", slot="9am"), ctx))

    with pytest.raises(oq.errors.CompensationError, match="refund API down") as caught:
        run(executor.undo(ctx))

    assert log == ["cancel booking-9am"] and len(caught.value.pending) == 1 and len(caught.value.completed) == 1
    assert [e.ok for e in seen if isinstance(e, oq.events.ToolUndone)] == [True, False]


def loop_with(replies: list[Any], tools: list[Any], **kw: Any) -> oq.ToolLoop:
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": FakeProvider(replies)}, clock=FakeClock())

    return oq.ToolLoop(llm, tools, **kw)


def test_the_loop_undoes_a_failed_run_when_asked() -> None:
    log: list[str] = []

    @oq.tool
    def deliver(slot: str) -> str:
        """Deliver."""
        raise oq.errors.ToolFatalError("the courier service closed the account")

    replies = [Reply.tool("charge", amount=500), Reply.tool("deliver", slot="9am")]

    with pytest.raises(oq.errors.ToolFatalError) as caught:
        loop_with(replies, [*shop(log), deliver], undo_on_failure=True).run("send it")

    assert log == ["refund 500 with True for charge-500"]
    assert any("Undone because the run failed: charge" in note for note in caught.value.__notes__)


def test_the_loop_leaves_side_effects_alone_by_default() -> None:
    log: list[str] = []

    @oq.tool
    def deliver(slot: str) -> str:
        """Deliver."""
        raise oq.errors.ToolFatalError("closed")

    with pytest.raises(oq.errors.ToolFatalError):
        loop_with([Reply.tool("charge", amount=500), Reply.tool("deliver", slot="x")], [*shop(log), deliver]).run("go")

    assert log == []


def test_a_failed_undo_in_the_loop_raises_a_compensation_error_caused_by_the_run_error() -> None:
    @oq.tool
    def deliver(slot: str) -> str:
        """Deliver."""
        raise oq.errors.ToolFatalError("closed")

    with pytest.raises(oq.errors.CompensationError) as caught:
        loop_with([Reply.tool("charge", amount=500), Reply.tool("deliver", slot="x")], [*shop([], refund_fails=True), deliver], undo_on_failure=True).run("go")

    assert isinstance(caught.value.__cause__, oq.errors.ToolFatalError)
