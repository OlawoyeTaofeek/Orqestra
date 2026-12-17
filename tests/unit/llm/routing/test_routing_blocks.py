from __future__ import annotations

import pytest

from orqestra.core.context import FakeClock
from orqestra.core.settings import FallbackSettings, RoutingSettings
from orqestra.core.types import ChatRequest, ModelCapabilities
from orqestra.llm.pricing import Price
from orqestra.llm.routing import (
    Candidate,
    Estimate,
    HealthTracker,
    estimate_input_tokens,
    estimate_output_tokens,
    estimate_request,
    order_candidates,
    plan_chain,
)


def cand(id: str, cost: float | None = None, skip: str | None = None) -> Candidate:
    est = Estimate(input_tokens=10, output_tokens=10, cost_usd=cost)

    return Candidate(id=id, estimate=est, skip=skip)


def ids(items: object) -> list[str]:
    return [c.id for c in items]  # type: ignore[attr-defined]


# ---------------------------------------------------------------- estimate
def test_input_tokens_grow_with_text() -> None:
    short = estimate_input_tokens(ChatRequest(messages="hello"))
    long = estimate_input_tokens(ChatRequest(messages="hello " * 500))

    assert short > 0
    assert long > short * 100


def test_output_tokens_precedence() -> None:
    caps = ModelCapabilities(max_output_tokens=1000)

    assert estimate_output_tokens(ChatRequest(messages="x", max_tokens=50), caps) == (
        50,
        False,
    )
    assert estimate_output_tokens(ChatRequest(messages="x"), caps) == (1000, False)
    assert estimate_output_tokens(ChatRequest(messages="x")) == (4096, True)


def test_estimate_request_priced_and_unpriced() -> None:
    request = ChatRequest(messages="hello", max_tokens=100)
    price = Price(input=1.0, output=2.0)
    est = estimate_request(request, price)

    assert est.priced
    assert est.cost_usd == pytest.approx(
        (est.input_tokens * 1.0 + 100 * 2.0) / 1_000_000
    )
    assert not estimate_request(request, None).priced


# ---------------------------------------------------------------- ordering
def test_priority_keeps_declared_order() -> None:
    items = [cand("a", 3), cand("b", 1), cand("c", None)]

    assert ids(order_candidates(items, "priority")) == ["a", "b", "c"]
    assert ids(order_candidates(items, "listed")) == ["a", "b", "c"]


def test_cost_orders_cheapest_first_unpriced_last_and_stable() -> None:
    items = [cand("u"), cand("x", 2), cand("y", 1), cand("z", 2)]

    assert ids(order_candidates(items, "cost")) == ["y", "x", "z", "u"]


def test_unknown_strategy_raises() -> None:
    with pytest.raises(ValueError):
        order_candidates([], "random")


# ------------------------------------------------------------------- plans
def test_chain_primary_then_rest_by_fallback_order() -> None:
    plan = plan_chain(
        [cand("a", 3), cand("b", 1)],
        [cand("f1", 5), cand("f2", 2)],
        strategy="cost",
        fallback_order="priority",
    )

    assert ids(plan.chain) == ["b", "a", "f1", "f2"]


def test_fallback_order_cost() -> None:
    plan = plan_chain(
        [cand("a", 1)], [cand("f1", 5), cand("f2", 2)], fallback_order="cost"
    )

    assert ids(plan.chain) == ["a", "f2", "f1"]


def test_explicit_fallback_order_only_lists_named() -> None:
    plan = plan_chain(
        [cand("a")],
        [cand("f1"), cand("f2"), cand("f3")],
        fallback_order=["f3", "zzz", "f1"],
    )

    assert ids(plan.chain) == ["a", "f3", "f1"]
    assert {c.id: c.skip for c in plan.skipped} == {
        "f2": "not in the explicit fallback order"
    }


def test_cap_skips_expensive_and_unpriced_with_reasons() -> None:
    plan = plan_chain(
        [cand("cheap", 0.001), cand("dear", 0.5), cand("none")], max_cost=0.01
    )

    assert ids(plan.chain) == ["cheap"]
    reasons = {c.id: c.skip for c in plan.skipped}
    assert "over the cap" in (reasons["dear"] or "")
    assert "cannot check" in (reasons["none"] or "")


def test_no_cap_allows_unpriced() -> None:
    assert ids(plan_chain([cand("none")]).chain) == ["none"]


def test_prior_skip_reason_is_kept() -> None:
    plan = plan_chain([cand("a", skip="no key"), cand("b")])

    assert ids(plan.chain) == ["b"]
    assert plan.skipped[0].skip == "no key"


def test_max_models_and_disabled_fallback() -> None:
    primary, others = [cand("a"), cand("b")], [cand("c")]

    assert ids(plan_chain(primary, others, max_models=2).chain) == ["a", "b"]
    assert ids(plan_chain(primary, others, fallback_enabled=False).chain) == ["a"]

    with pytest.raises(ValueError):
        plan_chain(primary, max_models=0)


def test_empty_when_nothing_usable() -> None:
    plan = plan_chain([cand("a", skip="x")])

    assert plan.chain == ()


def test_listed_alias_in_settings() -> None:
    assert RoutingSettings(strategy="listed").strategy == "priority"
    assert FallbackSettings(order="listed").order == "priority"
    assert FallbackSettings(order="m1").order == ("m1",)


# ------------------------------------------------------------------ health
def test_failure_cooldown_and_recovery() -> None:
    clock = FakeClock()
    health = HealthTracker(clock)

    assert health.is_available("m")

    health.record_failure("m", RuntimeError("boom"), cooldown=60)
    assert not health.is_available("m")
    assert health.cooldown_remaining("m") == pytest.approx(60)

    snap = health.snapshot("m")
    assert snap.total_failures == 1
    assert snap.last_error_type == "RuntimeError"
    assert not snap.available

    clock.advance(61)
    assert health.is_available("m")
    assert health.cooldown_remaining("m") == 0.0


def test_success_clears_cooldown_and_zero_cooldown_never_blocks() -> None:
    health = HealthTracker(FakeClock())

    health.record_failure("m", cooldown=30)
    health.record_success("m")
    snap = health.snapshot("m")

    assert (
        snap.available and snap.consecutive_failures == 0 and snap.total_successes == 1
    )

    health.record_failure("n", cooldown=0)
    assert health.is_available("n")
    assert health.snapshot("n").consecutive_failures == 1

    with pytest.raises(ValueError):
        health.record_failure("n", cooldown=-1)


def test_unknown_model_snapshot_and_reset() -> None:
    health = HealthTracker(FakeClock())

    assert health.snapshot("never").total_failures == 0

    health.record_failure("m")
    assert [s.key for s in health.snapshots()] == ["m"]
    health.reset("m")
    assert health.snapshots() == []
