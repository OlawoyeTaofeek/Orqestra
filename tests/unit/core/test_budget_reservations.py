"""Budgets that hold: reserve before each call, settle after, shared between workers."""

from __future__ import annotations

import asyncio
import random
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

import orqestra as oq
from orqestra.core.context import Budget
from orqestra.core.usage import Usage
from orqestra.stores import InMemoryBudgetStore, SQLiteBudgetStore
from orqestra.testing import FakeClock, FakeProvider, Reply

ROOT = Path(__file__).resolve().parents[3]
PRICE = oq.catalog.Price(input=1.0, output=10.0)  # $1 / $10 per million tokens


def llm_with(*replies: Any, price: Any = PRICE, settings: Any = None, **kw: Any) -> tuple[oq.LLM, FakeProvider]:
    fake = FakeProvider(replies, prices=price) if price is not None else FakeProvider(replies)
    llm = oq.LLM("fake:m", settings=settings or oq.Settings(), providers={"fake": fake}, clock=FakeClock(), retry=oq.Retry(max_attempts=1), **kw)

    return llm, fake


# ============================================================================
# BUDGET.RESERVE
# ============================================================================


def test_a_reservation_counts_until_it_is_settled() -> None:
    budget = Budget(max_cost_usd=1.0)
    first = budget.reserve(cost_usd=0.6, input_tokens=10, output_tokens=100)

    with pytest.raises(oq.BudgetExceededError, match=r"\$0.400000 is left of \$1.*\$0.600000 reserved"):
        budget.reserve(cost_usd=0.6, input_tokens=10, output_tokens=100)

    first.settle(Usage(input_tokens=10, output_tokens=5, cost_usd=0.05))
    budget.reserve(cost_usd=0.6, input_tokens=10, output_tokens=100)  # fits now: 0.05 spent + 0.6

    assert budget.cost_usd == pytest.approx(0.05) and budget.llm_calls == 1


def test_settle_and_release_act_once() -> None:
    budget = Budget(max_llm_calls=5)
    hold = budget.reserve(cost_usd=None, input_tokens=1, output_tokens=1)
    hold.settle(Usage(input_tokens=1, output_tokens=1))
    hold.settle(Usage(input_tokens=1, output_tokens=1))
    hold.release()

    assert budget.llm_calls == 1 and budget.snapshot()["reserved"] == {}


def test_calls_in_flight_count_toward_the_call_limit() -> None:
    budget = Budget(max_llm_calls=2)
    budget.reserve(cost_usd=None, input_tokens=1, output_tokens=1)
    budget.reserve(cost_usd=None, input_tokens=1, output_tokens=1)

    with pytest.raises(oq.BudgetExceededError, match="llm_calls"):
        budget.reserve(cost_usd=None, input_tokens=1, output_tokens=1)


def test_a_parent_refusal_leaves_nothing_reserved_on_the_child() -> None:
    tenant = Budget(max_cost_usd=1.0, name="tenant")
    tenant.record_usage(Usage(input_tokens=1, output_tokens=1, cost_usd=0.9))
    run = Budget(max_cost_usd=5.0, parent=tenant)

    with pytest.raises(oq.BudgetExceededError, match="'tenant'"):
        run.reserve(cost_usd=0.5, input_tokens=1, output_tokens=1)

    assert run.snapshot()["reserved"] == {} and tenant.snapshot()["reserved"] == {}
    assert run.remaining() == {"cost_usd": pytest.approx(0.1)}


def test_an_unknown_price_is_refused_by_a_cost_limit_unless_allowed() -> None:
    with pytest.raises(oq.errors.PricingUnavailableError, match="unpriced='allow'"):
        Budget(max_cost_usd=1).reserve(cost_usd=None, input_tokens=1, output_tokens=1, label="x:y")

    lenient = Budget(max_cost_usd=1, unpriced="allow")
    lenient.reserve(cost_usd=None, input_tokens=1, output_tokens=1).settle(Usage(input_tokens=1, output_tokens=1))
    assert lenient.unpriced_calls == 1 and lenient.cost_usd == 0

    Budget(max_llm_calls=3).reserve(cost_usd=None, input_tokens=1, output_tokens=1)  # no cost limit: nothing to protect


def test_a_reservation_left_by_a_crash_expires() -> None:
    now = [0.0]
    store = InMemoryBudgetStore(monotonic=lambda: now[0])
    budget = Budget(max_cost_usd=1.0, name="tenant", store=store, hold_ttl=60)
    budget.reserve(cost_usd=0.9, input_tokens=1, output_tokens=1)  # never settled: the worker died

    with pytest.raises(oq.BudgetExceededError):
        budget.reserve(cost_usd=0.9, input_tokens=1, output_tokens=1)

    now[0] = 61
    budget.reserve(cost_usd=0.9, input_tokens=1, output_tokens=1)


def test_a_shared_store_needs_a_budget_name() -> None:
    with pytest.raises(ValueError, match="own name"):
        Budget(max_cost_usd=1, store=InMemoryBudgetStore())


def test_reset_starts_the_budget_again() -> None:
    budget = Budget(max_cost_usd=1)
    budget.record_usage(Usage(input_tokens=1, output_tokens=1, cost_usd=1.0))
    budget.reset()

    assert budget.cost_usd == 0 and budget.exceeded() is None


# ============================================================================
# TOOL CALLS
# ============================================================================


def test_parallel_tool_calls_cannot_pass_the_tool_call_limit() -> None:
    ran: list[int] = []

    @oq.tool
    def ping(n: int) -> int:
        """Ping."""
        ran.append(n)
        return n

    budget = Budget(max_tool_calls=3)
    calls = [oq.ToolCall(name="ping", arguments={"n": n}) for n in range(10)]

    with pytest.raises(oq.BudgetExceededError, match="tool.calls"):
        asyncio.run(oq.tools.ToolExecutor([ping]).execute_many(calls, oq.RunContext(budget=budget)))

    assert budget.tool_calls == 3 and len(ran) <= 3


# ============================================================================
# THE CLIENT
# ============================================================================


def test_a_call_without_max_tokens_is_capped_to_what_the_budget_can_pay() -> None:
    llm, fake = llm_with(Reply("hi", usage=Usage(input_tokens=5, output_tokens=5)))
    run = oq.RunContext(budget=Budget(max_cost_usd=0.001))  # $0.001 at $10 per million output tokens: about 100 tokens

    llm.chat("hello", context=run)

    sent = fake.requests[0].max_tokens
    assert sent is not None and 16 <= sent <= 100


def test_a_call_whose_max_tokens_cannot_be_paid_is_not_sent() -> None:
    llm, fake = llm_with("hi")

    with pytest.raises(oq.BudgetExceededError, match="Lower max_tokens"):
        llm.chat("hello", max_tokens=100_000, context=oq.RunContext(budget=Budget(max_cost_usd=0.001)))

    assert fake.calls == 0


def test_a_failed_call_gives_its_reservation_back() -> None:
    llm, _ = llm_with(oq.errors.ProviderServerError("down"))
    budget = Budget(max_cost_usd=1.0)

    with pytest.raises(oq.errors.ProviderError):
        llm.chat("hello", max_tokens=10, context=oq.RunContext(budget=budget))

    assert budget.snapshot()["reserved"] == {} and budget.llm_calls == 0


def test_a_stream_settles_its_reservation_with_the_real_usage() -> None:
    llm, _ = llm_with(Reply("hello there", usage=Usage(input_tokens=10, output_tokens=20)))
    budget = Budget(max_cost_usd=1.0)

    text = "".join(llm.stream("hi", max_tokens=50, context=oq.RunContext(budget=budget)).text())

    assert text == "hello there" and budget.llm_calls == 1 and budget.output_tokens == 20
    assert budget.snapshot()["reserved"] == {}


def test_a_stream_closed_early_gives_its_reservation_back() -> None:
    llm, _ = llm_with(Reply("a long answer " * 20))
    budget = Budget(max_cost_usd=1.0)
    stream = llm.stream("hi", max_tokens=500, context=oq.RunContext(budget=budget))
    next(iter(stream.text()))
    stream.close()

    assert budget.snapshot()["reserved"] == {}


def test_the_settings_budget_applies_to_every_run() -> None:
    settings = oq.Settings.model_validate({"budget": {"max_cost_usd": 0.000001}})
    llm, fake = llm_with("hi", settings=settings)

    with pytest.raises(oq.BudgetExceededError):
        llm.chat("hello")

    with pytest.raises(oq.BudgetExceededError):
        oq.ToolLoop(llm, []).run("hello")

    assert fake.calls == 0


def test_the_settings_budget_blocks_unknown_prices_unless_allowed() -> None:
    strict, _ = llm_with("hi", price=None, settings=oq.Settings.model_validate({"budget": {"max_cost_usd": 1}}))

    with pytest.raises(oq.errors.PricingUnavailableError):
        strict.chat("hello")

    lenient, _ = llm_with("hi", price=None, settings=oq.Settings.model_validate({"budget": {"max_cost_usd": 1, "unpriced": "allow"}}))
    assert lenient.chat("hello").text == "hi"


def test_a_context_passed_in_keeps_its_own_budget() -> None:
    llm, _ = llm_with("hi", settings=oq.Settings.model_validate({"budget": {"max_cost_usd": 0.000001}}))

    assert llm.chat("hello", max_tokens=10, context=oq.RunContext()).text == "hi"


# ============================================================================
# PROOF: PARALLEL CALLS NEVER OVERSPEND (SCOPE.md D3)
# ============================================================================


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_500_parallel_calls_never_spend_more_than_the_budget(seed: int) -> None:
    """500 calls at once against $5. Each answer costs a random amount up to its max_tokens; the total stays <= $5."""
    rng = random.Random(seed)

    def answer(request: oq.ChatRequest) -> Reply:
        used = rng.randint(1, request.max_tokens or 1)
        return Reply("x", usage=Usage(input_tokens=5, output_tokens=used))

    price = oq.catalog.Price(input=0.0, output=10_000.0)  # $0.01 per output token: a 4,000-token answer costs $40
    fake = FakeProvider([answer] * 500, prices=price)
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, retry=oq.Retry(max_attempts=1))
    budget = Budget(max_cost_usd=5.0)
    ctx = oq.RunContext(budget=budget)

    async def one(index: int) -> str:
        try:
            await llm.achat(f"question {index}", context=ctx, max_tokens=rng.choice([None, 10, 50, 200]))
            return "ok"
        except oq.BudgetExceededError:
            return "refused"

    async def everything() -> list[str]:
        return await asyncio.gather(*(one(i) for i in range(500)))

    outcomes = asyncio.run(everything())

    assert budget.cost_usd <= 5.0 + 1e-9
    assert outcomes.count("ok") >= 1 and outcomes.count("refused") >= 1  # the limit was really tested
    assert budget.snapshot()["reserved"] == {}


# ============================================================================
# SQLITE: ONE BUDGET FOR MANY WORKERS
# ============================================================================


def test_two_budgets_on_one_sqlite_file_share_their_counters(tmp_path: Path) -> None:
    path = tmp_path / "budgets.db"
    a = Budget(max_cost_usd=1.0, name="tenant:acme", store=SQLiteBudgetStore(path))
    b = Budget(max_cost_usd=1.0, name="tenant:acme", store=SQLiteBudgetStore(path))
    other = Budget(max_cost_usd=1.0, name="tenant:zed", store=SQLiteBudgetStore(path))

    a.reserve(cost_usd=0.7, input_tokens=1, output_tokens=1)

    with pytest.raises(oq.BudgetExceededError):
        b.reserve(cost_usd=0.7, input_tokens=1, output_tokens=1)

    other.reserve(cost_usd=0.7, input_tokens=1, output_tokens=1)  # another tenant is not affected


def test_a_sqlite_hold_expires_by_wall_clock(tmp_path: Path) -> None:
    now = [1000.0]
    budget = Budget(max_cost_usd=1.0, name="t", store=SQLiteBudgetStore(tmp_path / "b.db", clock=lambda: now[0]), hold_ttl=30)
    budget.reserve(cost_usd=0.9, input_tokens=1, output_tokens=1)
    now[0] += 31

    budget.reserve(cost_usd=0.9, input_tokens=1, output_tokens=1)


WORKER = textwrap.dedent(
    """
    import sys
    from orqestra.core.context import Budget
    from orqestra.core.errors import BudgetExceededError
    from orqestra.core.usage import Usage
    from orqestra.stores import SQLiteBudgetStore

    budget = Budget(max_cost_usd=1.0, name="tenant:shared", store=SQLiteBudgetStore(sys.argv[1]))
    spent = 0
    for _ in range(200):
        try:
            hold = budget.reserve(cost_usd=0.01, input_tokens=1, output_tokens=1)
        except BudgetExceededError:
            break
        hold.settle(Usage(input_tokens=1, output_tokens=1, cost_usd=0.01))
        spent += 1
    print(spent)
    """
)


def test_four_processes_share_one_budget_without_overspending(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    SQLiteBudgetStore(path).close()  # create the tables before the workers race
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    env = {"PYTHONPATH": str(ROOT / "src"), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
    workers = [subprocess.Popen([sys.executable, str(script), str(path)], stdout=subprocess.PIPE, text=True, env=env) for _ in range(4)]
    counts = [int(worker.communicate(timeout=120)[0].strip()) for worker in workers]

    total = Budget(max_cost_usd=1.0, name="tenant:shared", store=SQLiteBudgetStore(path))

    assert sum(counts) == 100 and total.cost_usd == pytest.approx(1.0)  # 100 calls of $0.01, across 4 processes
