"""Costs are exact, an upper bound that says so, or unknown with the reason: never a confident wrong number.

Covers LiteLLM's full price grammar (service tiers, audio, reasoning, cache lifetimes, per-unit charges), the rules
that turn a cost into "unknown", costs the provider reports itself (OpenRouter, xAI), Gemini's audio tokens and
budgets on non-standard service tiers.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.core.blocks import CacheControl, ImagePart, TextPart
from orqestra.core.context import Budget, RunContext
from orqestra.core.events import UsageEvent
from orqestra.core.messages import HumanMessage
from orqestra.core.types import ChatRequest
from orqestra.core.usage import Usage
from orqestra.llm.capabilities import ModelCatalog
from orqestra.llm.litellm_prices import price_of
from orqestra.llm.pricing import Price, apply_cost
from orqestra.providers import OpenRouterProvider, XAIProvider
from orqestra.testing import FakeProvider, Reply

M = 1_000_000


# ============================================================================
# CONVERTING LITELLM'S FIELDS
# ============================================================================

GPT = {
    "mode": "chat",
    "input_cost_per_token": 1e-05,
    "output_cost_per_token": 5e-05,
    "cache_read_input_token_cost": 1e-06,
    "cache_creation_input_token_cost": 1.25e-05,
    "cache_creation_input_token_cost_above_12hr": 2.5e-05,
    "input_cost_per_token_above_272k_tokens": 2e-05,
    "output_cost_per_token_above_272k_tokens": 7.5e-05,
    "input_cost_per_token_priority": 2e-05,
    "output_cost_per_token_priority": 1e-04,
    "input_cost_per_token_above_272k_tokens_priority": 4e-05,
    "output_cost_per_token_above_272k_tokens_priority": 1.5e-04,
    "input_cost_per_token_flex": 5e-06,
    "output_cost_per_token_flex": 2.5e-05,  # flex has no long-prompt step: its long-prompt rate is unknown
    "input_cost_per_token_batches": 5e-06,  # no output rate: the batch tier is unusable
    "input_cost_per_audio_token": 4e-05,
    "output_cost_per_audio_token": 8e-05,
    "output_cost_per_reasoning_token": 6e-05,
    "search_context_cost_per_query": {"search_context_size_low": 0.01},  # a hosted tool: priced elsewhere
}


def test_every_per_token_rate_and_service_tier_is_read() -> None:
    price = price_of(GPT)

    assert price is not None
    assert (price.input, price.output, price.cached_input, price.cache_write) == (10.0, 50.0, 1.0, 12.5)
    assert (price.cache_write_extended, price.audio_input, price.audio_output, price.reasoning_output) == (25.0, 40.0, 80.0, 60.0)
    assert [(t.above_input_tokens, t.input, t.output) for t in price.tiers] == [(272_000, 20.0, 75.0)]
    assert sorted(price.service_tiers) == ["flex", "priority"]  # batch has no output rate
    assert price.service_tiers["priority"].tiers[0].output == 150.0
    assert price.service_tiers["flex"].valid_up_to_input_tokens == 272_000
    assert price.unpriced_units == ()


def test_cache_lifetimes_and_cache_read_names() -> None:
    claude = price_of({"input_cost_per_token": 3e-06, "output_cost_per_token": 1.5e-05,
                       "cache_creation_input_token_cost": 3.75e-06, "cache_creation_input_token_cost_above_1hr": 6e-06})
    deepseek = price_of({"input_cost_per_token": 2.8e-07, "output_cost_per_token": 4.2e-07, "input_cost_per_token_cache_hit": 2.8e-08})
    qwen = price_of({"input_cost_per_token": 2.5e-06, "output_cost_per_token": 7.5e-06,
                     "cache_read_input_token_cost": 5e-07, "explicit_cache_read_input_token_cost": 2.5e-07})

    assert claude is not None and (claude.cache_write, claude.cache_write_1h) == (3.75, 6.0)
    assert deepseek is not None and deepseek.cached_input == 0.028
    assert qwen is not None and (qwen.cached_input, qwen.cached_input_explicit) == (0.5, 0.25)


@pytest.mark.parametrize(
    ("extra", "unit"),
    [
        ({"input_cost_per_image": 0.001}, "image"),
        ({"output_cost_per_image": 0.04}, "output_image"),
        ({"input_cost_per_audio_per_second": 1e-04}, "audio"),
        ({"input_cost_per_video_per_second": 1e-03}, "video"),
        ({"input_cost_per_character": 1e-07}, "character"),
        ({"output_cost_per_video_token": 1e-04}, "output_video"),  # differs from the text output rate
        ({"input_cost_per_brand_new_thing": 1e-03}, "unrecognised:input_cost_per_brand_new_thing"),
    ],
)
def test_charges_orqestra_cannot_count_are_recorded(extra: dict[str, Any], unit: str) -> None:
    price = price_of({"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06, **extra})

    assert price is not None and price.unpriced_units == (unit,)


def test_media_tokens_at_the_text_rate_are_harmless() -> None:
    price = price_of({"input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06, "input_cost_per_image_token": 1e-06})

    assert price is not None and price.unpriced_units == ()


# ============================================================================
# EXACT, UPPER BOUND OR UNKNOWN
# ============================================================================

PRICE = Price(
    input=10.0,
    output=50.0,
    cached_input=1.0,
    cache_write=12.5,
    cache_write_1h=20.0,
    cache_write_extended=25.0,
    audio_input=40.0,
    audio_output=80.0,
    reasoning_output=60.0,
    service_tiers={"priority": Price(input=20.0, output=100.0)},
)


def test_the_service_tier_that_served_the_call_sets_the_price() -> None:
    usage = Usage(input_tokens=M, output_tokens=M)

    assert PRICE.breakdown(usage).cost == 60.0
    assert PRICE.breakdown(usage, service_tier="default").cost == 60.0
    assert PRICE.breakdown(usage, service_tier="priority").cost == 120.0
    assert PRICE.breakdown(usage.evolve(provider_data={"service_tier": "priority"})).cost == 120.0

    unknown = PRICE.breakdown(usage, service_tier="flex")
    assert unknown.cost is None and "'flex' service tier" in (unknown.note or "")


def test_audio_and_reasoning_have_their_own_rates() -> None:
    usage = Usage(input_tokens=2 * M, output_tokens=3 * M, input_audio_tokens=M, output_audio_tokens=M, reasoning_tokens=M)

    # text in 1M x 10 + audio in 1M x 40 + text out 1M x 50 + reasoning 1M x 60 + audio out 1M x 80
    assert PRICE.breakdown(usage) == (240.0, None)


@pytest.mark.parametrize(
    ("usage", "missing"),
    [
        (Usage(input_tokens=M, output_tokens=1, input_audio_tokens=10), "audio input"),
        (Usage(input_tokens=M, output_tokens=10, output_audio_tokens=10), "audio output"),
        (Usage(input_tokens=M, output_tokens=1, cache_write_tokens=10), "cache writes"),
    ],
)
def test_usage_without_a_rate_makes_the_cost_unknown(usage: Usage, missing: str) -> None:
    found = Price(input=1.0, output=2.0).breakdown(usage)

    assert found.cost is None and missing in (found.note or "")


def test_one_hour_cache_writes_are_exact_when_the_usage_splits_them() -> None:
    usage = Usage(
        input_tokens=3 * M,
        output_tokens=0,
        cache_write_tokens=2 * M,
        provider_data={"cache_creation": {"ephemeral_5m_input_tokens": M, "ephemeral_1h_input_tokens": M}},
    )

    # 1M plain x 10 + 1M five-minute x 12.5 + 1M one-hour x 20
    assert PRICE.breakdown(usage, long_cache=True) == (42.5, None)


def test_a_longer_cache_lifetime_without_a_split_is_an_upper_bound() -> None:
    usage = Usage(input_tokens=2 * M, output_tokens=0, cache_write_tokens=M)

    assert PRICE.breakdown(usage) == (22.5, None)  # default lifetime: exact

    bound = PRICE.breakdown(usage, long_cache=True)
    assert bound.cost == 35.0 and (bound.note or "").startswith("upper bound")  # every write at the longest rate (25)

    unknown = Price(input=10.0, output=50.0, cache_write=12.5).breakdown(usage, long_cache=True)
    assert unknown.cost is None and "longer cache lifetime" in (unknown.note or "")


def test_cache_reads_without_a_known_rate_are_an_upper_bound() -> None:
    found = Price(input=10.0, output=0.0).breakdown(Usage(input_tokens=2 * M, output_tokens=0, cached_input_tokens=M))

    assert found.cost == 20.0 and (found.note or "").startswith("upper bound")


def test_explicit_cache_reads_use_the_higher_rate_when_they_could_be_either() -> None:
    price = Price(input=2.5, output=0.0, cached_input=0.5, cached_input_explicit=0.25)
    usage = Usage(input_tokens=M, output_tokens=0, cached_input_tokens=M)

    assert price.breakdown(usage) == (0.5, None)  # no cache hints: the automatic cache served it

    bound = price.breakdown(usage, explicit_cache=True)
    assert bound.cost == 0.5 and "higher of the automatic and explicit" in (bound.note or "")


def test_per_unit_charges_make_only_the_calls_that_incur_them_unknown() -> None:
    price = Price(input=1.0, output=1.0, unpriced_units=("image",))
    usage = Usage(input_tokens=M, output_tokens=0)

    assert price.breakdown(usage).cost == 1.0
    assert price.breakdown(usage, media={"image"}).cost is None

    for always in ("character", "output_video"):
        assert Price(input=1.0, output=1.0, unpriced_units=(always,)).breakdown(usage).cost is None


def test_apply_cost_keeps_the_note() -> None:
    priced = apply_cost(Usage(input_tokens=M, output_tokens=0), PRICE, service_tier="flex")

    assert priced.cost_usd is None and "'flex'" in (priced.price_note or "")


def test_notes_survive_adding_usages() -> None:
    total = Usage(input_tokens=1, price_note="a") + Usage(input_tokens=1, price_note="b") + Usage(input_tokens=1, price_note="a")

    assert total.price_note == "a; b"


# ============================================================================
# THROUGH THE CLIENT
# ============================================================================


def _llm(price: dict[str, Any], *replies: Reply) -> tuple[oq.LLM, FakeProvider]:
    catalog = ModelCatalog.from_dict({"provider": "fake", "models": {"m": {"pricing": price}}}, provider="fake")
    fake = FakeProvider(list(replies), catalog=catalog)
    oq.catalog.set_price_sources("catalog")

    return oq.LLM("fake:m", providers={"fake": fake}), fake


@pytest.fixture(autouse=True)
def _reset_sources() -> Any:
    yield
    oq.catalog.set_price_sources()


TIERED = {"input": 1.0, "output": 2.0, "service_tiers": {"flex": {"input": 0.5, "output": 1.0}}}


def test_the_reported_service_tier_prices_the_call() -> None:
    usage = Usage(input_tokens=M, output_tokens=M, provider_data={"service_tier": "flex"})
    llm, _ = _llm(TIERED, Reply("hi", usage=usage))

    assert llm.chat("x").usage.cost_usd == 1.5


def test_the_requested_service_tier_prices_the_call_when_none_is_reported() -> None:
    llm, _ = _llm(TIERED, Reply("hi", usage=Usage(input_tokens=M, output_tokens=M)))

    assert llm.chat("x", provider_options={"fake": {"service_tier": "flex"}}).usage.cost_usd == 1.5


def test_a_different_tier_reported_than_requested_leaves_the_cost_unknown() -> None:
    usage = Usage(input_tokens=M, output_tokens=M, provider_data={"service_tier": "priority"})
    llm, _ = _llm(TIERED, Reply("hi", usage=usage))

    reply = llm.chat("x", provider_options={"fake": {"service_tier": "fast"}})

    assert reply.usage.cost_usd is None and reply.usage.price_source is None
    assert "'fast'" in (reply.usage.price_note or "") and "'priority'" in (reply.usage.price_note or "")


def test_sent_images_reach_the_per_unit_rule() -> None:
    llm, _ = _llm({"input": 1.0, "output": 1.0, "unpriced_units": ["image"]},
                  Reply("a", usage=Usage(input_tokens=10, output_tokens=1)), Reply("b", usage=Usage(input_tokens=10, output_tokens=1)))
    image = ImagePart.from_bytes(b"\x89PNG\r\n\x1a\n", media_type="image/png")

    assert llm.chat("text only").usage.cost_usd is not None
    assert llm.chat([HumanMessage([TextPart(text="look"), image])]).usage.cost_usd is None


def test_a_one_hour_cache_hint_reaches_the_long_cache_rule() -> None:
    usage = Usage(input_tokens=2 * M, output_tokens=0, cache_write_tokens=M)
    llm, _ = _llm({"input": 10.0, "output": 50.0, "cache_write": 12.5, "cache_write_1h": 20.0}, Reply("a", usage=usage))
    hinted = HumanMessage([TextPart(text="long context", cache_control=CacheControl(ttl="1h"))])

    reply = llm.chat([hinted])

    assert reply.usage.cost_usd == 30.0 and (reply.usage.price_note or "").startswith("upper bound")


def test_a_budget_reserves_at_the_requested_tier_and_refuses_an_unknown_one() -> None:
    llm, fake = _llm(TIERED, Reply("a", usage=Usage(input_tokens=10, output_tokens=10)))
    ctx = RunContext(bus=llm.bus, clock=llm.clock, budget=Budget(max_cost_usd=1.0))

    llm.chat("x", context=ctx, provider_options={"fake": {"service_tier": "flex"}})

    with pytest.raises(oq.errors.PricingUnavailableError):
        llm.chat("x", context=ctx, provider_options={"fake": {"service_tier": "priority"}})

    assert fake.calls == 1  # the unknown tier was refused before anything was sent


# ============================================================================
# COSTS THE PROVIDER REPORTS
# ============================================================================


def _reply(usage: dict[str, Any], **extra: Any) -> httpx2.MockTransport:
    body = {"id": "r", "model": "m", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": usage, **extra}

    return httpx2.MockTransport(lambda request: httpx2.Response(200, json=body))


def _chat(provider: Any) -> Usage:
    response = asyncio.run(provider.chat(ChatRequest(messages="hi", model="m")))

    return response.usage  # type: ignore[no-any-return]


def test_openrouter_reports_what_the_call_cost() -> None:
    usage = _chat(OpenRouterProvider(api_key="k", transport=_reply({"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.00042})))

    assert (usage.cost_usd, usage.price_source) == (0.00042, "provider")


def test_xai_reports_the_cost_in_ticks() -> None:
    usage = _chat(XAIProvider(api_key="k", transport=_reply({"prompt_tokens": 10, "completion_tokens": 5, "cost_in_usd_ticks": 37_500_000})))

    assert (usage.cost_usd, usage.price_source) == (0.00375, "provider")


@pytest.mark.parametrize("bad", [None, -1, "0.1", True])
def test_a_missing_or_odd_reported_cost_is_not_trusted(bad: Any) -> None:
    usage = _chat(OpenRouterProvider(api_key="k", transport=_reply({"prompt_tokens": 10, "completion_tokens": 5, "cost": bad})))

    assert usage.cost_usd is None and usage.price_source is None


def test_the_reported_cost_wins_over_any_price_list() -> None:
    provider = OpenRouterProvider(
        api_key="k",
        transport=_reply({"prompt_tokens": M, "completion_tokens": 0, "cost": 0.5}),
        prices={"m": Price(input=99.0, output=99.0)},  # even your own price: the provider knows what it billed
    )
    llm = oq.LLM("openrouter:m", providers={"openrouter": provider})

    reply = llm.chat("x")

    assert (reply.usage.cost_usd, reply.usage.price_source) == (0.5, "provider")


def test_the_service_tier_in_the_body_reaches_the_usage() -> None:
    usage = _chat(OpenRouterProvider(api_key="k", transport=_reply({"prompt_tokens": 1, "completion_tokens": 1}, service_tier="flex")))

    assert usage.provider_data["service_tier"] == "flex"


def test_streamed_usage_carries_the_reported_cost() -> None:
    chunks = [
        {"id": "r", "model": "m", "choices": [{"delta": {"content": "hi"}}]},
        {"id": "r", "model": "m", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.001}},
    ]
    text = "\n\n".join([*(f"data: {json.dumps(c)}" for c in chunks), "data: [DONE]"]) + "\n\n"
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"}))
    provider = OpenRouterProvider(api_key="k", transport=transport)

    async def usage_events() -> list[UsageEvent]:
        return [e async for e in provider.stream(ChatRequest(messages="hi", model="m")) if isinstance(e, UsageEvent)]

    events = asyncio.run(usage_events())

    assert [(e.usage.cost_usd, e.usage.price_source) for e in events] == [(0.001, "provider")]


# ============================================================================
# GEMINI AUDIO TOKENS
# ============================================================================


def test_gemini_audio_tokens_are_counted_apart_from_text() -> None:
    raw = {
        "promptTokenCount": 100,
        "candidatesTokenCount": 40,
        "cachedContentTokenCount": 20,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 70}, {"modality": "AUDIO", "tokenCount": 30}],
        "cacheTokensDetails": [{"modality": "AUDIO", "tokenCount": 10}, {"modality": "TEXT", "tokenCount": 10}],
        "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 25}],
    }

    usage = Usage.from_provider(raw, provider="gemini")

    assert (usage.input_audio_tokens, usage.output_audio_tokens) == (20, 25)  # 30 audio in, 10 of them from the cache


def test_gemini_cached_audio_is_charged_at_its_own_rate() -> None:
    raw = {
        "promptTokenCount": 2 * M,
        "candidatesTokenCount": 0,
        "cachedContentTokenCount": M,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": M}, {"modality": "AUDIO", "tokenCount": M}],
        "cacheTokensDetails": [{"modality": "AUDIO", "tokenCount": M}],
    }
    usage = Usage.from_provider(raw, provider="gemini")
    price = Price(input=1.0, output=1.0, cached_input=0.1, audio_input=3.0, cached_audio_input=0.3)

    found = price.breakdown(usage)
    assert found.cost == pytest.approx(1.3) and found.note is None  # 1M text x 1.0 + 1M cached audio x 0.3
    assert Price(input=1.0, output=1.0, cached_input=0.1, audio_input=3.0).breakdown(usage).cost is None
