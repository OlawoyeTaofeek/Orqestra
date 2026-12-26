# tests/unit/llm/providers/test_qwen.py
"""Qwen (Alibaba Cloud Model Studio): regions, key, catalog and one mocked call. No network."""

from __future__ import annotations

import httpx2
import pytest

import orqestra as oq
from orqestra.catalog import price_for
from orqestra.core.context import FakeClock
from orqestra.core.errors import ConfigurationError, MissingCredentialsError
from orqestra.core.settings import Settings
from orqestra.llm.providers.qwen import config
from orqestra.providers import QwenProvider, get_provider_factory


def test_the_default_region_is_singapore_and_each_region_has_its_own_address() -> None:
    assert QwenProvider(api_key="k").base_url == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    assert QwenProvider(api_key="k", region="cn").base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert QwenProvider(api_key="k", region="us").base_url.startswith("https://dashscope-us.")
    assert QwenProvider(api_key="k", region="hk").base_url.startswith("https://cn-hongkong.dashscope.")


def test_an_unknown_region_is_refused_and_lists_the_choices() -> None:
    with pytest.raises(ConfigurationError, match="intl"):
        QwenProvider(api_key="k", region="mars")


def test_an_explicit_base_url_wins_over_the_region() -> None:
    provider = QwenProvider(api_key="k", region="cn", base_url="https://ws1.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/")

    assert provider.base_url == "https://ws1.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"


def test_the_key_comes_from_dashscope_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "q-key")

    assert QwenProvider().api_key == "q-key"

    monkeypatch.delenv("DASHSCOPE_API_KEY")

    with pytest.raises(MissingCredentialsError):
        QwenProvider()


def test_qwen_and_dashscope_are_both_registered_names() -> None:
    assert get_provider_factory("qwen") is QwenProvider
    assert get_provider_factory("dashscope") is QwenProvider


def test_the_catalog_prices_qwen_plus_with_its_long_prompt_tier() -> None:
    price = price_for("qwen", "qwen-plus")

    assert price is not None and price.input == 0.4
    assert price.tiers[0].above_input_tokens == 262144 and price.tiers[0].input == 1.2
    assert config.CATALOG.get("qwen-plus-latest") is config.CATALOG.get("qwen-plus")  # alias


def test_a_chat_call_goes_to_the_regional_address_with_the_bearer_key() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        body = {
            "id": "r",
            "model": "qwen-plus",
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100_000, "completion_tokens": 0},
        }

        return httpx2.Response(200, json=body)

    provider = QwenProvider(api_key="q-key", region="intl", transport=httpx2.MockTransport(handler))
    llm = oq.LLM("qwen:qwen-plus", settings=Settings(), providers={"qwen": provider}, clock=FakeClock())
    response = llm.chat("hi")

    assert response.text == "hello"
    assert str(seen[0].url) == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer q-key"
    assert response.cost_usd == pytest.approx(0.04)  # 100K input tokens at $0.4 per million


def test_newer_series_and_dated_ids_are_priced() -> None:
    flash = price_for("qwen", "qwen3.7-flash-2026-07-15")  # dated id is an alias of qwen3.7-flash

    assert flash is not None and flash.input == 0.03
    assert [t.above_input_tokens for t in flash.tiers] == [32768, 262144]
    assert price_for("qwen", "qwen3.8-max") is not None


def test_the_full_price_list_loads_with_tiers_and_aliases() -> None:
    coder = price_for("qwen", "qwen3-coder-flash-2025-07-28")

    assert coder is not None and [t.above_input_tokens for t in coder.tiers] == [32768, 131072, 262144]
    assert price_for("qwen", "kimi-k3") is not None and price_for("qwen", "glm-5.3") is not None
    assert price_for("qwen", "qwen3.5-397b-a17b").output == 3.6  # type: ignore[union-attr]
    assert len(config.CATALOG.ids()) == 38


def test_a_listed_model_without_stated_abilities_is_not_refused_locally() -> None:
    caps = QwenProvider(api_key="k").capabilities("qwen3.8-max")

    assert not caps.verified and caps.tools  # unverified: the provider decides, nothing is blocked here
