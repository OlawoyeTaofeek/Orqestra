# tests/unit/llm/providers/test_live_prices.py
"""Live model lists as the source of prices: Together, OpenRouter, the generic refresh, and the order of truth. No network."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.core.context import FakeClock
from orqestra.core.settings import Settings, configure, reset_settings
from orqestra.llm.pricing import Price
from orqestra.providers import HuggingFaceHub, OpenRouterProvider, TogetherProvider

# Shaped like Together's reference: a bare array; "pricing" holds numbers.
TOGETHER_LIST = [
    {"id": "acme/chat-1", "object": "model", "created": 1, "type": "chat", "display_name": "Acme Chat", "organization": "Acme",
     "context_length": 131072, "pricing": {"hourly": 0, "input": 0.3, "output": 0.6, "base": 0, "finetune": 0, "cached_input": 0.1}},
    {"id": "acme/embed-1", "type": "embedding", "context_length": 8192, "pricing": {"input": 0.02, "output": 0}},
    {"id": "acme/pic-1", "type": "image", "pricing": {"input": 0.04, "output": 0}},  # billed per image: must stay unpriced
    {"id": "acme/free-1", "type": "chat"},  # no pricing at all
]

# Shaped like OpenRouter's reference: prices are strings in dollars PER TOKEN.
def router_page(ids: list[str], nxt: str | None) -> dict[str, Any]:
    models = [
        {"id": i, "name": i.upper(), "created": 1692901234, "context_length": 8192,
         "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
         "pricing": {"prompt": "0.00003", "completion": "0.00006", "input_cache_read": "0.000015"},
         "top_provider": {"context_length": 8192, "max_completion_tokens": 4096},
         "supported_parameters": ["tools", "temperature"]}
        for i in ids
    ]
    models.append({"id": f"{ids[0]}-var", "pricing": {"prompt": "-1", "completion": "-1"}})  # variable price
    models.append({"id": f"{ids[0]}-free", "pricing": {"prompt": "0", "completion": "0"}})

    return {"data": models, "links": {"next": nxt} if nxt else {}, "totalCount": 99}


def together(transport: httpx2.MockTransport | None = None, **kw: Any) -> TogetherProvider:
    t = transport or httpx2.MockTransport(lambda r: httpx2.Response(200, json=TOGETHER_LIST))

    return TogetherProvider(api_key="k", transport=t, **kw)


def test_together_list_is_a_bare_array_with_prices_per_million() -> None:
    listings = {m.id: m for m in asyncio.run(together().alist_models())}
    chat = listings["acme/chat-1"]

    assert (chat.name, chat.kind, chat.context_length) == ("Acme Chat", "chat", 131072)
    assert (chat.input_price, chat.output_price, chat.cached_input_price) == (0.3, 0.6, 0.1)
    assert listings["acme/embed-1"].input_price == 0.02
    assert listings["acme/pic-1"].kind == "image" and listings["acme/pic-1"].input_price is None  # per-image billing is not a token price
    assert listings["acme/free-1"].to_price() is None  # missing, not zero


def test_refresh_makes_price_come_from_the_live_list_and_an_override_still_wins() -> None:
    p = together()
    assert p.price("acme/chat-1") is None  # nothing shipped for it

    asyncio.run(p.refresh_prices())
    assert p.price("acme/chat-1") == Price(input=0.3, output=0.6, cached_input=0.1)
    assert p.price("acme/pic-1") is None and p.price("acme/free-1") is None

    mine = together(prices={"acme/chat-1": Price(input=9.0, output=9.0)})
    asyncio.run(mine.refresh_prices())
    assert mine.price("acme/chat-1").input == 9.0  # type: ignore[union-attr]


def test_a_shipped_price_is_replaced_by_the_live_one_for_the_same_model() -> None:
    shipped = oq.providers.TogetherProvider(api_key="k").catalog.ids()[0]  # any model the catalog prices
    old = TogetherProvider(api_key="k").price(shipped)
    assert old is not None
    live = [{"id": shipped, "type": "chat", "pricing": {"input": 123.0, "output": 456.0}}]
    p = TogetherProvider(api_key="k", transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=live)))
    asyncio.run(p.refresh_prices())

    assert p.price(shipped).input == 123.0  # type: ignore[union-attr]  # live beats shipped


def test_openrouter_prices_are_converted_from_dollars_per_token() -> None:
    pages = {"/api/v1/models": router_page(["a/m"], None)}
    p = OpenRouterProvider(api_key="k", transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=pages[r.url.path])))
    listings = {m.id: m for m in asyncio.run(p.alist_models())}
    m = listings["a/m"]

    assert (m.input_price, m.output_price, m.cached_input_price) == (30.0, 60.0, 15.0)  # "0.00003" per token = $30 per million
    assert (m.context_length, m.max_output_tokens) == (8192, 4096)
    assert m.input_modalities == ("text", "image") and "tools" in m.supported_parameters
    assert listings["a/m-var"].input_price is None  # "-1" means the price varies: unknown, never a number
    assert listings["a/m-free"].input_price == 0.0 and listings["a/m-free"].to_price() == Price(input=0.0, output=0.0)


def test_openrouter_follows_the_next_page_link() -> None:
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url.query, "utf-8") if isinstance(request.url.query, bytes) else str(request.url.query))
        first = not request.url.params.get("offset")

        return httpx2.Response(200, json=router_page(["p/one"], "/api/v1/models?offset=500&limit=500") if first else router_page(["p/two"], None))

    p = OpenRouterProvider(api_key="k", transport=httpx2.MockTransport(handler))
    ids = [m.id for m in asyncio.run(p.alist_models())]

    assert "p/one" in ids and "p/two" in ids and len(seen) == 2


def test_the_client_refreshes_every_provider_and_a_failure_does_not_raise() -> None:
    good = together()
    bad = OpenRouterProvider(api_key="k", transport=httpx2.MockTransport(lambda r: httpx2.Response(500, json={"error": "down"})))
    llm = oq.LLM(
        models=[oq.Model("together:acme/chat-1", id="t"), oq.Model("openrouter:a/m", id="o")],
        settings=Settings(), providers={"together": good, "openrouter": bad}, clock=FakeClock(),
    )
    result = llm.refresh_prices()

    assert result["together"] == len(TOGETHER_LIST)
    assert isinstance(result["openrouter"], Exception)  # reported, not raised: that provider keeps its shipped catalog
    assert good.price("acme/chat-1") is not None


def test_a_chat_cost_uses_the_live_price() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json=TOGETHER_LIST)

        body = {"id": "r", "model": "acme/chat-1", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}}

        return httpx2.Response(200, json=body)

    p = together(httpx2.MockTransport(handler))
    llm = oq.LLM("together:acme/chat-1", settings=Settings(), providers={"together": p}, clock=FakeClock())
    llm.refresh_prices()

    assert llm.chat("hi").cost_usd == pytest.approx(0.3)


def test_huggingface_hub_reads_llm_yml_then_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    configure(Settings.model_validate({"providers": {"huggingface": {"options": {"provider": "fal-ai", "bill_to": "my-org"}, "timeout": 90}}}))

    try:
        hub = HuggingFaceHub.from_settings()

        assert (hub.api_key, hub.provider, hub.bill_to, hub.timeout) == ("hf_env", "fal-ai", "my-org", 90)
    finally:
        reset_settings()

    assert HuggingFaceHub.from_settings().provider == "auto"  # nothing configured: Hugging Face chooses


def test_region_from_llm_yml_reaches_the_qwen_provider() -> None:
    llm = oq.LLM(
        models=[oq.Model("qwen:qwen-plus", id="q", api_key="k")],
        settings=Settings.model_validate({"providers": {"qwen": {"region": "us"}}}), clock=FakeClock(),
    )
    provider = llm._provider("qwen", "q")

    assert provider.base_url.startswith("https://dashscope-us.")
