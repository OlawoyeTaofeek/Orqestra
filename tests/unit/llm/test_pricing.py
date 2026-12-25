# tests/unit/llm/test_pricing.py
"""Tests for orqestra.llm.pricing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orqestra.core.errors import ConfigurationError, PricingUnavailableError
from orqestra.core.settings import ModelEntry
from orqestra.core.usage import Usage
from orqestra.llm import (
    Price,
    PriceTier,
    apply_cost,
    price_for,
    price_from_entry,
    require_price,
)


# ----------------------------------------------------------------------- cost
def test_cached_and_uncached_input_are_priced_separately() -> None:
    price = Price(input=2.0, output=10.0, cached_input=0.10)
    usage = Usage(input_tokens=10_000, output_tokens=500, cached_input_tokens=8_000)

    # 2,000 x 2 + 8,000 x 0.10 + 500 x 10 = 9,800 per million
    assert price.cost(usage) == 0.0098


def test_a_missing_cached_rate_falls_back_to_the_input_rate() -> None:
    price = Price(input=2.0, output=10.0)

    assert price.cost(Usage(input_tokens=1_000, cached_input_tokens=400)) == 0.002


def test_cache_writes_have_their_own_rate() -> None:
    price = Price(input=3.0, output=15.0, cached_input=0.3, cache_write=3.75)
    usage = Usage(input_tokens=1_000, cached_input_tokens=200, cache_write_tokens=100)

    # 700 x 3 + 200 x 0.3 + 100 x 3.75 = 2,535 per million
    assert price.cost(usage) == pytest.approx(0.002535)


def test_reasoning_tokens_are_billed_once_as_output() -> None:
    price = Price(input=1.0, output=10.0)
    usage = Usage(input_tokens=100, output_tokens=1_000, reasoning_tokens=800)

    assert price.cost(usage) == pytest.approx(0.0101)


def test_money_is_exact_not_binary_noise() -> None:
    assert Price(input=0.006, output=0.0).cost(Usage(input_tokens=1_000_000)) == 0.006


def test_no_reported_usage_means_unknown_cost() -> None:
    assert Price(input=1.0, output=1.0).cost(Usage()) is None


def test_estimate_before_a_call() -> None:
    price = Price(input=1.0, output=2.0)

    assert price.estimate(1_000, 500) == pytest.approx(0.002)

    with pytest.raises(ValueError, match="negative"):
        price.estimate(-1)


def test_free_prices() -> None:
    assert Price(input=0, output=0).is_free
    assert not Price(input=0, output=0, tiers=(PriceTier(above_input_tokens=10, input=1, output=1),)).is_free
    assert not Price(input=0.1, output=0).is_free


# ---------------------------------------------------------------------- tiers
LONG = Price(input=2.0, output=10.0, cached_input=0.1, tiers=(PriceTier(above_input_tokens=272_000, input=4.0, output=15.0),))


def test_a_long_prompt_is_billed_at_the_tier_rates_for_the_whole_request() -> None:
    at_threshold = LONG.estimate(272_000, 1_000)
    above = LONG.estimate(272_001, 1_000)

    assert at_threshold == pytest.approx((272_000 * 2 + 1_000 * 10) / 1e6)
    assert above == pytest.approx((272_001 * 4 + 1_000 * 15) / 1e6)


def test_a_tier_does_not_borrow_the_base_cached_rate() -> None:
    # the tier names no cached rate, so cached tokens cost the tier's input rate, not the base 0.1
    assert LONG.estimate(300_000, 0, cached_input_tokens=100_000) == pytest.approx(300_000 * 4 / 1e6)


def test_the_last_matching_tier_wins() -> None:
    price = Price(
        input=1.0,
        output=1.0,
        tiers=(PriceTier(above_input_tokens=100, input=2, output=2), PriceTier(above_input_tokens=1_000, input=3, output=3)),
    )

    assert price.estimate(500) == pytest.approx(500 * 2 / 1e6)
    assert price.estimate(5_000) == pytest.approx(5_000 * 3 / 1e6)


def test_beyond_the_known_rates_the_cost_is_unknown_not_low() -> None:
    price = Price(input=2.0, output=6.0, valid_up_to_input_tokens=200_000)

    assert price.estimate(200_000) is not None
    assert price.estimate(200_001) is None
    assert price.cost(Usage(input_tokens=250_000, output_tokens=10)) is None


def test_tiers_must_increase_and_stay_inside_the_valid_range() -> None:
    with pytest.raises(ValidationError, match="increasing"):
        Price(
            input=1,
            output=1,
            tiers=(PriceTier(above_input_tokens=10, input=1, output=1), PriceTier(above_input_tokens=5, input=1, output=1)),
        )

    with pytest.raises(ValidationError, match="never apply"):
        Price(input=1, output=1, tiers=(PriceTier(above_input_tokens=50, input=1, output=1),), valid_up_to_input_tokens=50)

    with pytest.raises(ValidationError):
        Price(input=-1, output=1)


# ------------------------------------------------------------------ apply_cost
def test_apply_cost_fills_a_missing_cost() -> None:
    usage = apply_cost(Usage(input_tokens=1_000, output_tokens=100), Price(input=1.0, output=2.0))

    assert usage.cost_usd == pytest.approx(0.0012)


def test_a_cost_the_provider_reported_is_kept() -> None:
    reported = Usage(input_tokens=1_000, output_tokens=100, cost_usd=0.5)
    price = Price(input=1.0, output=2.0)

    assert apply_cost(reported, price).cost_usd == 0.5
    assert apply_cost(reported, price, overwrite=True).cost_usd == pytest.approx(0.0012)


def test_nothing_to_price_leaves_no_cost_and_says_why() -> None:
    usage = Usage(input_tokens=5)

    unpriced = apply_cost(usage, None)
    assert unpriced.cost_usd is None and unpriced.price_note == "no price is known for this model"
    assert apply_cost(Usage(), Price(input=1, output=1)).cost_usd is None
    assert apply_cost(Usage(input_tokens=300_000), Price(input=1, output=1, valid_up_to_input_tokens=100)).cost_usd is None


# ------------------------------------------------------------ config overrides
def test_an_entry_with_both_rates_replaces_the_catalog_price() -> None:
    base = Price(input=2.0, output=10.0, cached_input=0.1, tiers=(PriceTier(above_input_tokens=100, input=4, output=15),))
    entry = ModelEntry(id="x", model="groq:x", input_cost_per_mtok=1.0, output_cost_per_mtok=3.0)

    assert price_from_entry(entry, base) == Price(input=1.0, output=3.0)


def test_an_entry_with_one_rate_takes_the_other_from_the_catalog() -> None:
    base = Price(input=2.0, output=10.0)

    assert price_from_entry(ModelEntry(id="x", model="groq:x", output_cost_per_mtok=4.0), base) == Price(input=2.0, output=4.0)


def test_an_entry_with_one_rate_and_no_catalog_price_is_an_error() -> None:
    with pytest.raises(ConfigurationError, match="Set both"):
        price_from_entry(ModelEntry(id="x", model="groq:x", input_cost_per_mtok=1.0), None)


def test_an_entry_without_rates_keeps_the_catalog_price() -> None:
    base = Price(input=2.0, output=10.0)

    assert price_from_entry(ModelEntry(id="x", model="groq:x"), base) is base
    assert price_from_entry(ModelEntry(id="x", model="groq:x"), None) is None


# ---------------------------------------------------------------------- lookup
def test_price_for_follows_the_same_order_as_calls() -> None:
    from orqestra.llm.litellm_prices import LiteLLMPrices
    from orqestra.llm.price_sources import set_price_sources

    price = price_for("groq", "openai/gpt-oss-120b")  # LiteLLM and models.json agree on it (checked 2026-12-19)
    only_litellm = LiteLLMPrices.shipped().catalog("mistral")
    assert only_litellm is not None
    mistral_model = only_litellm.ids()[0]  # models.json lists no Mistral model

    assert price is not None and (price.input, price.output) == (0.33, 0.71)
    assert price_for("qwen", "qwen-flash") is not None  # only in models.json: still priced
    assert price_for("mistral", mistral_model) is not None  # only in LiteLLM

    set_price_sources("catalog")

    try:
        assert price_for("mistral", mistral_model) is None
    finally:
        set_price_sources()

    assert price_for("groq", "no-such-model") is None
    assert price_for("no-such-provider", "x") is None


def test_every_ollama_model_is_free() -> None:
    price = price_for("ollama", "anything:7b")

    assert price is not None and price.is_free


def test_require_price_names_what_is_missing() -> None:
    assert require_price("openai", "gpt-6-luna").input == 0.1

    with pytest.raises(PricingUnavailableError) as info:
        require_price("groq", "llama-3.3-70b-versatile")  # listed, but Groq publishes no price

    assert "groq:llama-3.3-70b-versatile" in str(info.value)
