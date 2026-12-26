"""Routing, retry and fallback through ``LLM(models=...)``."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from orqestra.core.context import FakeClock
from orqestra.core.errors import (
    FallbackExhaustedError,
    InvalidRequestError,
    RateLimitError,
    RoutingError,
    ServiceUnavailableError,
    UnknownProviderError,
)
from orqestra.core.events import EventBus
from orqestra.core.settings import LLMSettings, ModelEntry, Settings
from orqestra.core.types import ModelCapabilities
from orqestra.llm import LLM, Model
from orqestra.routing import Fallback, Retry, Routing
from orqestra.settings import as_entries
from orqestra.testing import FakeProvider


class Person(BaseModel):
    name: str = ""


def providers(**scripts: list[Any]) -> dict[str, FakeProvider]:
    return {name: FakeProvider(script, name=name) for name, script in scripts.items()}


def make(models: Any, fakes: dict[str, FakeProvider], **kw: Any) -> LLM:
    kw.setdefault("retry", Retry(max_attempts=1))

    return LLM(
        models=models,
        settings=Settings(),
        providers=fakes,
        bus=EventBus(),
        clock=FakeClock(),
        **kw,
    )


def priced(ref: str, id: str, cost: float | None) -> Model:
    if cost is None:
        return Model(ref, id=id)

    return Model(ref, id=id, input_cost_per_mtok=cost, output_cost_per_mtok=cost)


# ------------------------------------------------------------------ one model
def test_single_string_model_works_and_is_recorded() -> None:
    fakes = providers(a=["hello"])
    r = make("a:m1", fakes).chat("hi")

    assert r.text == "hello" and r.model == "m1"
    assert (
        r.routing is not None
        and r.routing.chain == ["m1"]
        and r.routing.reason == "only model configured"
    )


def test_single_model_object_and_failure_is_the_raw_error() -> None:
    fakes = providers(a=[RateLimitError("slow down")])

    with pytest.raises(RateLimitError):
        make(Model("a:m1", id="main"), fakes).chat("hi")


def test_unknown_provider_error_is_raised_unwrapped() -> None:
    with pytest.raises(UnknownProviderError):
        make("nope:m1", {}).chat("hi")


def test_named_model_is_explicit_no_routing_no_fallback() -> None:
    fakes = providers(a=[RateLimitError("x")], b=["from b"])
    llm = make(["a:m1", "b:m2"], fakes)

    with pytest.raises(RateLimitError):
        llm.chat("hi", model="m1")

    assert fakes["b"].calls == 0

    llm2 = make(["a:m1", "b:m2"], providers(a=["ok a"], b=["ok b"]))
    r = llm2.chat("hi", model="m2")

    assert (
        r.text == "ok b" and r.routing is not None and r.routing.strategy == "explicit"
    )


# ------------------------------------------------------------------- ordering
def test_priority_uses_declared_order_and_records_candidates() -> None:
    r = make(["a:m1", "b:m2"], providers(a=["A"], b=["B"])).chat("hi")

    assert r.text == "A"
    assert r.routing is not None
    assert r.routing.chosen == "m1" and r.routing.chain == ["m1", "m2"]
    assert [c.id for c in r.routing.candidates] == ["m1", "m2"]
    assert r.routing.reason.startswith("priority")


def test_cost_strategy_picks_cheapest_priced_first_unpriced_last() -> None:
    models = [
        priced("a:dear", "dear", 10.0),
        priced("b:cheap", "cheap", 0.1),
        priced("c:none", "none", None),
    ]
    fakes = providers(a=["A"], b=["B"], c=["C"])
    r = make(models, fakes, routing=Routing(strategy="cost")).chat("hi", max_tokens=50)

    assert r.text == "B"
    assert r.routing is not None and r.routing.chain == ["cheap", "dear", "none"]
    assert r.routing.reason.startswith("cost: cheapest")
    assert r.routing.candidates[1].estimated_cost_usd is not None
    assert r.routing.candidates[2].estimated_cost_usd is None


def test_prefer_makes_the_rest_fallback_only() -> None:
    fakes = providers(a=["A"], b=["B"], c=["C"])
    r = make(["a:m1", "b:m2", "c:m3"], fakes, routing=Routing(prefer=["m2"])).chat("hi")

    assert r.text == "B" and r.routing is not None
    assert r.routing.chain == ["m2", "m1", "m3"]
    assert [c.role for c in r.routing.candidates] == ["primary", "fallback", "fallback"]


# ------------------------------------------------------------------- fallback
def test_fallback_moves_to_the_next_model_and_traces_it() -> None:
    fakes = providers(a=[RateLimitError("429")], b=["from b"])
    llm = make(["a:m1", "b:m2"], fakes)
    seen: list[str] = []
    llm.bus.subscribe(lambda e: seen.append(e.type))
    r = llm.chat("hi")

    assert r.text == "from b" and r.model == "m2" and r.fallback_used
    assert [(a.number, a.kind, a.status, a.model) for a in r.attempts] == [
        (1, "primary", "error", "m1"),
        (2, "fallback", "success", "m2"),
    ]
    assert "llm.routed" in seen and "llm.fallback.triggered" in seen
    assert seen.count("llm.request.failed") == 0


def test_attempt_numbers_continue_across_retries_and_targets() -> None:
    fakes = providers(
        a=[ServiceUnavailableError("503"), ServiceUnavailableError("503")], b=["ok"]
    )
    r = make(
        ["a:m1", "b:m2"],
        fakes,
        retry=Retry(max_attempts=2, initial_delay=0.01, jitter=False),
    ).chat("hi")

    assert [(a.number, a.kind) for a in r.attempts] == [
        (1, "primary"),
        (2, "retry"),
        (3, "fallback"),
    ]
    assert [a.ok for a in r.attempts] == [False, False, True]


def test_all_models_failing_raises_fallback_exhausted_with_every_error() -> None:
    fakes = providers(
        a=[RateLimitError("a down")], b=[ServiceUnavailableError("b down")]
    )

    with pytest.raises(FallbackExhaustedError) as caught:
        make(["a:m1", "b:m2"], fakes).chat("hi")

    assert caught.value.attempted == ["a:m1", "b:m2"]
    assert [type(e) for e in caught.value.errors] == [
        RateLimitError,
        ServiceUnavailableError,
    ]


def test_request_errors_do_not_fall_back() -> None:
    fakes = providers(a=[InvalidRequestError("bad prompt")], b=["never"])

    with pytest.raises(InvalidRequestError):
        make(["a:m1", "b:m2"], fakes).chat("hi")

    assert fakes["b"].calls == 0


def test_fallback_disabled_and_max_models() -> None:
    off = providers(a=[RateLimitError("x")], b=["B"])

    with pytest.raises(RateLimitError):
        make(["a:m1", "b:m2"], off, fallback=Fallback(enabled=False)).chat("hi")

    capped = providers(a=[RateLimitError("x")], b=[RateLimitError("y")], c=["C"])

    with pytest.raises(FallbackExhaustedError) as caught:
        make(["a:m1", "b:m2", "c:m3"], capped, fallback=Fallback(max_models=2)).chat(
            "hi"
        )

    assert capped["c"].calls == 0 and caught.value.attempted == ["a:m1", "b:m2"]


def test_explicit_fallback_order() -> None:
    fakes = providers(a=[RateLimitError("x")], b=["B"], c=["C"])
    r = make(
        ["a:m1", "b:m2", "c:m3"], fakes, fallback=Fallback(order=["m3", "m2"])
    ).chat("hi")

    assert r.text == "C"


def test_cooldown_skips_a_failed_model_then_lets_it_back() -> None:
    fakes = providers(a=[RateLimitError("x"), "A again"], b=["B1", "B2", "B3"])
    llm = make(["a:m1", "b:m2"], fakes, fallback=Fallback(cooldown=60))

    assert llm.chat("one").text == "B1"

    second = llm.chat("two")

    assert second.text == "B2" and second.routing is not None
    assert second.routing.chain == ["m2"] and "cooling down" in (
        second.routing.candidates[0].skipped or ""
    )
    assert not llm.health.is_available("m1")

    llm.clock.advance(61)  # type: ignore[attr-defined]

    assert llm.chat("three").text == "A again"


def test_when_every_model_is_cooling_down_they_are_tried_anyway() -> None:
    fakes = providers(a=[RateLimitError("x"), "A"])
    llm = make("a:m1", fakes, fallback=Fallback(cooldown=60))

    with pytest.raises(RateLimitError):
        llm.chat("one")

    r = llm.chat("two")

    assert (
        r.text == "A"
        and r.routing is not None
        and "cooldown was ignored" in r.routing.reason
    )


# ------------------------------------------------------------ cost and capability
def test_cost_cap_skips_expensive_models_and_raises_when_none_fit() -> None:
    models = [priced("a:dear", "dear", 100.0), priced("b:cheap", "cheap", 0.01)]
    fakes = providers(a=["A"], b=["B"])
    r = make(models, fakes, routing=Routing(max_cost_per_request=0.001)).chat(
        "hi", max_tokens=100
    )

    assert r.text == "B" and r.routing is not None
    assert "over the cap" in (r.routing.candidates[0].skipped or "")

    with pytest.raises(RoutingError) as caught:
        make(
            models,
            providers(a=["A"], b=["B"]),
            routing=Routing(max_cost_per_request=1e-12),
        ).chat("hi", max_tokens=100)

    assert "dear" in str(caught.value) and "cheap" in str(caught.value)


def test_models_lacking_a_needed_capability_are_skipped() -> None:
    weak = Model(
        "a:weak",
        id="weak",
        capabilities=ModelCapabilities(
            verified=True, json_mode=False, structured_output=False
        ),
    )
    strong = Model("b:strong", id="strong")
    r = make([weak, strong], providers(a=['{"name": "x"}'], b=['{"name": "y"}'])).chat(
        "hi", response_format=Person
    )

    assert r.text == '{"name": "y"}' and r.parsed == Person(name="y")
    assert r.routing is not None
    assert (r.routing.candidates[0].skipped or "").startswith("lacks ")
    assert r.routing.chain == ["strong"]


def test_no_usable_model_is_a_routing_error_with_reasons() -> None:
    weak = [
        Model(
            f"a:w{i}",
            id=f"w{i}",
            capabilities=ModelCapabilities(
                verified=True, structured_output=False, json_mode=False
            ),
        )
        for i in range(2)
    ]

    with pytest.raises(RoutingError) as caught:
        make(weak, providers(a=["x"])).chat("hi", response_format=Person)

    assert "w0" in str(caught.value) and "lacks" in str(caught.value)


# --------------------------------------------------------------------- others
def test_stream_uses_the_first_routed_model() -> None:
    fakes = providers(a=["streamed"], b=["other"])
    stream = make(["a:m1", "b:m2"], fakes).stream("hi")
    text = "".join(getattr(e, "text", "") for e in stream)

    assert (
        text == "streamed"
        and stream.response.routing is not None
        and stream.response.routing.chosen == "m1"
    )


def test_routing_applies_to_models_in_settings_without_models_argument() -> None:
    settings = Settings(
        llm=LLMSettings(
            models=(ModelEntry(id="x", model="a:m1"), ModelEntry(id="y", model="b:m2"))
        )
    )
    llm = LLM(
        settings=settings,
        providers=providers(a=[RateLimitError("x")], b=["B"]),
        retry=Retry(max_attempts=1),
        clock=FakeClock(),
    )

    assert llm.chat("hi").text == "B"


def test_default_in_settings_pins_one_model() -> None:
    settings = Settings(
        llm=LLMSettings(
            default="y",
            models=(ModelEntry(id="x", model="a:m1"), ModelEntry(id="y", model="b:m2")),
        )
    )
    llm = LLM(
        settings=settings, providers=providers(a=["A"], b=["B"]), clock=FakeClock()
    )
    r = llm.chat("hi")

    assert r.text == "B" and r.routing is not None and r.routing.strategy == "explicit"


def test_repr_and_models_argument_forms() -> None:
    assert repr(LLM(models="a:m1", settings=Settings())) == "LLM(models=1)"
    assert repr(LLM(models=["a:m1", "b:m2"], settings=Settings())) == "LLM(models=2)"


# ----------------------------------------------------------------- Model/as_entries
def test_model_id_defaults_to_a_safe_model_name() -> None:
    assert Model("deepseek:deepseek-chat").id == "deepseek-chat"
    assert Model("together:openai/gpt-oss-120b").id == "openai-gpt-oss-120b"
    assert Model("ollama:llama3.2:3b").id == "llama3.2-3b"
    assert Model("openai:gpt-5", id="main", temperature=0.2).temperature == 0.2
    assert isinstance(Model("openai:gpt-5"), ModelEntry)


def test_as_entries_accepts_one_or_many_and_disambiguates_strings() -> None:
    assert [e.id for e in as_entries("openai:gpt-5")] == ["gpt-5"]
    assert [e.id for e in as_entries(["openai:gpt-4o", "azure:gpt-4o"])] == [
        "gpt-4o",
        "azure-gpt-4o",
    ]
    assert [
        e.id for e in as_entries([Model("openai:gpt-4o", id="main"), "azure:gpt-4o"])
    ] == ["main", "gpt-4o"]

    with pytest.raises(ValueError):
        as_entries([])

    with pytest.raises(ValueError):
        as_entries([Model("a:m", id="same"), Model("b:n", id="same")])
