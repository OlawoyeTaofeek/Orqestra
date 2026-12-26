# tests/unit/llm/providers/test_huggingface.py
"""Hugging Face Inference Providers: the live model list, price by routing policy, and model-name suffixes. No network."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.catalog import ModelListing
from orqestra.core.context import FakeClock
from orqestra.core.settings import Settings
from orqestra.providers import HuggingFaceProvider

# Shaped like the example in Hugging Face's "Hub API" page (prices in USD per million tokens).
LIST = {
    "object": "list",
    "data": [
        {
            "id": "deepseek-ai/DeepSeek-V4-Pro",
            "object": "model",
            "owned_by": "deepseek-ai",
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "providers": [
                {"provider": "novita", "status": "live", "context_length": 1048576, "pricing": {"input": 1.69, "output": 3.38},
                 "supports_tools": True, "supports_structured_output": False, "first_token_latency_ms": 1490, "throughput": 24.7},
                {"provider": "together", "status": "live", "context_length": 512000, "pricing": {"input": 2.1, "output": 4.4},
                 "supports_tools": True, "supports_structured_output": True, "first_token_latency_ms": 611, "throughput": 40.1},
                {"provider": "fireworks-ai", "status": "live", "context_length": 1048576, "supports_tools": True, "throughput": 45.4},
                {"provider": "featherless-ai", "status": "live", "is_model_author": False},
                {"provider": "deepinfra", "status": "error", "pricing": {"input": 0.1, "output": 0.2}},
            ],
        },
        {"id": "plain/model", "object": "model", "owned_by": "plain"},
    ],
}
MODEL = "deepseek-ai/DeepSeek-V4-Pro"


def provider() -> HuggingFaceProvider:
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, json=LIST))

    return HuggingFaceProvider(api_key="hf_x", transport=transport)


def loaded() -> HuggingFaceProvider:
    p = provider()
    asyncio.run(p.refresh_prices())

    return p


def test_the_live_list_is_parsed_and_missing_fields_stay_none() -> None:
    listings = asyncio.run(provider().alist_models())
    pro = listings[0]

    assert isinstance(pro, ModelListing) and pro.id == MODEL and pro.owned_by == "deepseek-ai"
    assert len(pro.offers) == 5 and pro.offers[1].provider == "together"
    assert pro.offers[2].input_price is None and pro.offers[2].supports_structured_output is None  # not 0 or False
    assert pro.offers[0].context_length == 1048576 and pro.offers[0].supports_structured_output is False
    assert listings[1].offers == ()  # a model with no backend list is still listed
    assert pro.raw["owned_by"] == "deepseek-ai"  # the entry as sent is kept


def test_policy_choice_follows_the_documented_meanings() -> None:
    pro = asyncio.run(provider().alist_models())[0]

    assert pro.choose().provider == "fireworks-ai"  # fastest = highest throughput (the default)
    assert pro.choose("cheapest").provider == "novita"  # lowest output price among live, priced offers (deepinfra is in error)
    assert pro.choose("together").provider == "together"
    assert pro.choose("preferred") is None  # depends on the user's account settings
    assert pro.highest_price().provider == "together"


def test_price_depends_on_the_suffix() -> None:
    p = loaded()

    assert p.price(f"{MODEL}:cheapest").output == 3.38
    assert p.price(f"{MODEL}:together").output == 4.4
    # default and ":fastest" pick fireworks-ai, which publishes no price, so the highest live price is used
    assert p.price(MODEL).output == 4.4
    assert p.price(f"{MODEL}:preferred").output == 4.4
    assert p.price("not/listed") is None


def test_a_response_carries_a_cost_for_the_chosen_backend() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json=LIST)

        seen.append(request)
        body: dict[str, Any] = {
            "id": "r", "model": MODEL,
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0},
        }

        return httpx2.Response(200, json=body)

    p = HuggingFaceProvider(api_key="hf_x", transport=httpx2.MockTransport(handler))
    asyncio.run(p.refresh_prices())
    llm = oq.LLM(f"huggingface:{MODEL}:cheapest", settings=Settings(), providers={"huggingface": p}, clock=FakeClock())
    response = llm.chat("hi")

    assert str(seen[0].url) == "https://router.huggingface.co/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer hf_x"
    assert response.cost_usd == pytest.approx(1.69)  # 1M input tokens at novita's rate


def test_the_standard_models_list_works_for_any_openai_style_provider() -> None:
    body = {"data": [{"id": "a", "owned_by": "x"}, {"id": "b"}, {"nope": 1}]}
    q = oq.providers.QwenProvider(api_key="k", transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=body)))
    listings = asyncio.run(q.alist_models())

    assert [m.id for m in listings] == ["a", "b"] and listings[0].owned_by == "x"
