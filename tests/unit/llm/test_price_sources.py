"""Prices from LiteLLM's list: conversion, the order of sources, and the source recorded on every cost."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.core.errors import ConfigurationError, ProviderError
from orqestra.core.usage import Usage
from orqestra.llm.capabilities import ModelCatalog
from orqestra.llm.litellm_prices import (
    LITELLM_SOURCE_URL,
    LiteLLMPrices,
    cache_path,
    litellm_prices,
    litellm_snapshot_from_upstream,
    price_of,
    use_litellm_prices,
)
from orqestra.llm.price_sources import aupdate_prices, price_sources, set_price_sources
from orqestra.llm.pricing import Price
from orqestra.testing import FakeProvider, Reply


@pytest.fixture(autouse=True)
def _fresh_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("ORQESTRA_HOME", str(tmp_path / "home"))  # never read or write the real ~/.orqestra
    use_litellm_prices(None)
    set_price_sources()
    yield
    use_litellm_prices(None)
    set_price_sources()


def _snapshot(models: dict[str, dict[str, dict[str, Any]]], fetched_on: str = "2026-12-01") -> LiteLLMPrices:
    return LiteLLMPrices({"format": 1, "fetched_on": fetched_on, "commit": "abc123", "models": models})


def _catalog(provider: str, model: str, price: dict[str, float], verified_on: str = "2026-10-01") -> ModelCatalog:
    return ModelCatalog.from_dict({"provider": provider, "verified_on": verified_on, "models": {model: {"pricing": price}}})


CHEAP = {"mode": "chat", "input_cost_per_token": 1.5e-07, "output_cost_per_token": 6e-07}


# ============================================================================
# CONVERSION
# ============================================================================


def test_per_token_prices_become_per_million_without_rounding_noise() -> None:
    price = price_of({**CHEAP, "cache_read_input_token_cost": 7.5e-08, "cache_creation_input_token_cost": 1.875e-07})

    assert price == Price(input=0.15, output=0.6, cached_input=0.075, cache_write=0.1875)


def test_long_prompt_rates_become_tiers() -> None:
    price = price_of(
        {
            "mode": "chat",
            "input_cost_per_token": 3e-06,
            "output_cost_per_token": 1.5e-05,
            "input_cost_per_token_above_200k_tokens": 6e-06,
            "output_cost_per_token_above_200k_tokens": 2.25e-05,
            "cache_read_input_token_cost_above_200k_tokens": 6e-07,
        }
    )

    assert price is not None
    assert [(t.above_input_tokens, t.input, t.output, t.cached_input) for t in price.tiers] == [(200_000, 6.0, 22.5, 0.6)]
    assert price.valid_up_to_input_tokens is None


def test_a_half_described_tier_ends_the_known_range_instead_of_being_dropped() -> None:
    # dropping the 128k step would charge 150k-token prompts the short-prompt rate: too low
    price = price_of(
        {
            "mode": "chat",
            "input_cost_per_token": 3e-06,
            "output_cost_per_token": 1.5e-05,
            "input_cost_per_token_above_200k_tokens": 6e-06,
            "output_cost_per_token_above_200k_tokens": 2.25e-05,
            "input_cost_per_token_above_128k_tokens": 4e-06,  # no output rate for this step
        }
    )

    assert price is not None
    assert price.tiers == () and price.valid_up_to_input_tokens == 128_000
    assert price.cost(Usage(input_tokens=100_000, output_tokens=10)) is not None
    assert price.cost(Usage(input_tokens=150_000, output_tokens=10)) is None


@pytest.mark.parametrize(
    "entry",
    [
        {"mode": "embedding", "input_cost_per_token": 1e-07, "output_cost_per_token": 0},
        {"mode": "chat", "input_cost_per_token": 1e-07},
        {"mode": "chat", "input_cost_per_token": -1, "output_cost_per_token": 1e-07},
        {"mode": "chat", "input_cost_per_token": "0.1", "output_cost_per_token": 1e-07},
    ],
    ids=["not-chat", "no-output-price", "negative", "text-not-number"],
)
def test_entries_without_a_usable_chat_price_are_skipped(entry: dict[str, Any]) -> None:
    assert price_of(entry) is None


def test_the_snapshot_keeps_our_providers_under_our_names_without_prefixes() -> None:
    upstream = {
        "sample_spec": {"mode": "chat", "litellm_provider": "openai"},
        "gpt-4o-mini": {**CHEAP, "litellm_provider": "openai", "supports_vision": True},
        "openai/gpt-4o-mini": {"mode": "chat", "litellm_provider": "openai", "input_cost_per_token": 9e-06, "output_cost_per_token": 9e-06},
        "fireworks_ai/accounts/fireworks/models/llama-v3p1-8b": {**CHEAP, "litellm_provider": "fireworks_ai"},
        "dashscope/qwen-plus": {**CHEAP, "litellm_provider": "dashscope"},
        "bedrock/anthropic.claude": {**CHEAP, "litellm_provider": "bedrock"},
        "text-embedding-3-small": {"mode": "embedding", "litellm_provider": "openai", "input_cost_per_token": 2e-08, "output_cost_per_token": 0},
    }

    snapshot = litellm_snapshot_from_upstream(upstream, commit="deadbeef", fetched_on=date(2026, 12, 19), license_text="MIT License ...")

    assert snapshot["commit"] == "deadbeef" and snapshot["fetched_on"] == "2026-12-19" and snapshot["license"] == "MIT License ..."
    assert list(snapshot["models"]["openai"]) == ["gpt-4o-mini"]  # the prefixed duplicate and the embedding are left out
    assert snapshot["models"]["openai"]["gpt-4o-mini"]["input_cost_per_token"] == 1.5e-07  # the first one, unprefixed
    assert "supports_vision" not in snapshot["models"]["openai"]["gpt-4o-mini"]  # only price fields are kept
    assert list(snapshot["models"]["fireworks"]) == ["accounts/fireworks/models/llama-v3p1-8b"]
    assert list(snapshot["models"]["qwen"]) == ["qwen-plus"]
    assert "bedrock" not in snapshot["models"]


def test_lookups_match_case_and_dated_snapshots_but_never_guess_unlisted_models() -> None:
    prices = _snapshot({"openai": {"gpt-4o-mini": CHEAP}})

    assert prices.price("openai", "GPT-4o-mini") == Price(input=0.15, output=0.6)
    assert prices.price("openai", "gpt-4o-mini-2024-07-18") == Price(input=0.15, output=0.6)
    assert prices.price("openai", "gpt-unknown") is None
    assert prices.price("anthropic", "gpt-4o-mini") is None


def test_a_file_that_is_not_a_snapshot_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="not a LiteLLM price snapshot"):
        LiteLLMPrices({"models": {}})


def test_the_shipped_snapshot_loads_and_carries_its_origin() -> None:
    prices = LiteLLMPrices.shipped()

    assert len(prices) > 100
    assert prices.fetched_on is not None and prices.commit
    assert "openai" in prices.providers()


# ============================================================================
# THE ORDER OF SOURCES
# ============================================================================


def _provider(**kwargs: Any) -> FakeProvider:
    return FakeProvider(catalog=_catalog("fake", "m", {"input": 1.0, "output": 2.0}), **kwargs)


def test_litellm_comes_before_models_json_by_default() -> None:
    use_litellm_prices(_snapshot({"fake": {"m": CHEAP}}))

    found = _provider().priced("m")

    assert (found.price, found.source, found.checked_on) == (Price(input=0.15, output=0.6), "litellm", date(2026, 12, 1))


def test_models_json_answers_for_models_litellm_does_not_price() -> None:
    use_litellm_prices(_snapshot({"fake": {"other": CHEAP}}))

    found = _provider().priced("m")

    assert (found.price, found.source, found.checked_on) == (Price(input=1.0, output=2.0), "catalog", date(2026, 10, 1))


def test_the_order_can_be_changed_or_litellm_left_out() -> None:
    use_litellm_prices(_snapshot({"fake": {"m": CHEAP, "only-litellm": CHEAP}}))

    set_price_sources("catalog", "litellm")
    assert _provider().priced("m").source == "catalog"
    assert _provider().priced("only-litellm").source == "litellm"

    set_price_sources("catalog")
    assert price_sources() == ("catalog",)
    assert _provider().priced("only-litellm").price is None


@pytest.mark.parametrize("sources", [("nope",), ("litellm", "litellm")])
def test_unknown_or_repeated_sources_are_refused(sources: tuple[str, ...]) -> None:
    with pytest.raises(ConfigurationError, match="Price sources"):
        set_price_sources(*sources)  # type: ignore[arg-type]


def test_your_own_price_always_wins() -> None:
    use_litellm_prices(_snapshot({"fake": {"m": CHEAP}}))

    found = _provider(prices={"m": Price(input=5.0, output=5.0)}).priced("m")

    assert (found.price, found.source, found.checked_on) == (Price(input=5.0, output=5.0), "yours", None)


# ============================================================================
# THE SOURCE ON EVERY COST
# ============================================================================


def test_a_response_says_which_list_priced_it() -> None:
    use_litellm_prices(_snapshot({"fake": {"m": CHEAP}}))
    llm = oq.LLM("fake:m", providers={"fake": _provider(replies=[Reply("hi", usage=Usage(input_tokens=1_000_000, output_tokens=1_000_000))])})

    usage = llm.chat("hello").usage

    assert usage.cost_usd == pytest.approx(0.75)
    assert (usage.price_source, usage.price_checked_on) == ("litellm", date(2026, 12, 1))


def test_an_unpriced_response_has_no_source() -> None:
    llm = oq.LLM("fake:nothing", providers={"fake": FakeProvider(["hi"])})

    usage = llm.chat("hello").usage

    assert usage.cost_usd is None and usage.price_source is None


def test_a_total_priced_from_two_sources_says_mixed_and_keeps_the_oldest_date() -> None:
    a = Usage(input_tokens=1, output_tokens=1, cost_usd=0.1, price_source="litellm", price_checked_on=date(2026, 12, 1))
    b = Usage(input_tokens=1, output_tokens=1, cost_usd=0.1, price_source="catalog", price_checked_on=date(2026, 10, 1))
    unpriced = Usage(input_tokens=1, output_tokens=1)

    assert ((a + b).price_source, (a + b).price_checked_on) == ("mixed", date(2026, 10, 1))
    assert ((a + a).price_source, (a + unpriced).price_source) == ("litellm", "litellm")


# ============================================================================
# A NEWER COPY ON REQUEST
# ============================================================================

UPSTREAM = {"gpt-4o-mini": {**CHEAP, "litellm_provider": "openai"}}


def _serve(monkeypatch: pytest.MonkeyPatch, response: httpx2.Response) -> list[httpx2.Request]:
    """Answer the price download with ``response`` instead of the network; returns the requests it saw."""
    seen: list[httpx2.Request] = []
    real = httpx2.AsyncClient

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return response

    def client(**options: Any) -> httpx2.AsyncClient:
        return real(**options, transport=httpx2.MockTransport(handler))

    monkeypatch.setattr(httpx2, "AsyncClient", client)  # update_prices imports httpx2 when it runs

    return seen


async def test_update_downloads_saves_and_uses_the_new_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, httpx2.Response(200, json=UPSTREAM))

    prices = await aupdate_prices()

    assert [str(r.url) for r in seen] == [LITELLM_SOURCE_URL]
    assert seen[0].headers["user-agent"] == "orqestra-price-update"  # generic: says nothing about who runs it

    target = cache_path()
    assert target is not None and target.is_file()
    assert json.loads(target.read_text(encoding="utf-8"))["models"]["openai"]["gpt-4o-mini"]["input_cost_per_token"] == 1.5e-07
    assert litellm_prices() is prices

    use_litellm_prices(None)  # a new process: the saved copy is newer than the shipped snapshot, so it is used
    reloaded = litellm_prices()
    assert reloaded is not None and reloaded.origin == str(target)


async def test_a_failed_download_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    before = litellm_prices()
    _serve(monkeypatch, httpx2.Response(503))

    with pytest.raises(ProviderError):
        await aupdate_prices()

    assert litellm_prices() is before
    assert cache_path() is not None and not cache_path().is_file()  # type: ignore[union-attr]


async def test_a_download_without_our_providers_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, httpx2.Response(200, json={"x": {**CHEAP, "litellm_provider": "bedrock"}}))

    with pytest.raises(ConfigurationError, match="no prices"):
        await aupdate_prices()


def test_a_damaged_saved_copy_falls_back_to_the_snapshot() -> None:
    target = cache_path()
    assert target is not None
    target.parent.mkdir(parents=True)
    target.write_text("{not json", encoding="utf-8")

    prices = litellm_prices()

    assert prices is not None and prices.origin.endswith("litellm_prices.json") and "catalogs" not in prices.origin
