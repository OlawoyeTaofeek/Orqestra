# tests/unit/llm/providers/test_catalog_wiring.py
"""Catalogs, prices and credentials as the providers and the client use them (HTTP is mocked)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from typing import Any, TypeVar

import httpx2
import pytest

from orqestra.catalog import ModelCatalog, Price
from orqestra.core.blocks import ImagePart, TextPart
from orqestra.core.context import Budget, FakeClock, RunContext
from orqestra.core.errors import (
    CapabilityMismatchError,
    MissingCredentialsError,
    UnsupportedFeatureError,
    UnsupportedParameterError,
)
from orqestra.core.messages import HumanMessage
from orqestra.core.settings import DEFAULT_API_KEY_ENV, Settings
from orqestra.core.types import ChatRequest, ModelCapabilities
from orqestra.core.usage import Usage
from orqestra.llm import LLM
from orqestra.providers import (
    BaseProvider,
    HuggingFaceProvider,
    MoonshotProvider,
    OpenAIChatProvider,
    OpenAIStyleProvider,
    get_provider_factory,
    provider_names,
)
from orqestra.testing import FakeProvider, Reply

T = TypeVar("T")


def run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def reply(**usage: Any) -> httpx2.MockTransport:
    body = {"id": "r", "model": "m", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": usage}

    return httpx2.MockTransport(lambda request: httpx2.Response(200, json=body))


def acme_catalog() -> ModelCatalog:
    return ModelCatalog.from_dict(
        {
            "provider": "acme",
            "models": {
                "text-only": {
                    "context_window": 1000,
                    "max_output_tokens": 100,
                    "capabilities": {"input_modalities": ["text"], "tools": False, "structured_output": False},
                    "reasoning_efforts": ["low", "max"],
                    "pricing": {"input": 1.0, "output": 2.0},
                }
            },
        }
    )


def style(**kw: Any) -> OpenAIStyleProvider:
    return OpenAIStyleProvider(name="acme", base_url="http://acme.test/v1", api_key="k", **kw)


# --------------------------------------------------- what a provider reports
def test_capabilities_and_prices_come_from_the_catalog() -> None:
    provider = style(catalog=acme_catalog())

    assert not provider.capabilities("text-only").tools and provider.capabilities("text-only").verified
    assert provider.price("text-only") == Price(input=1.0, output=2.0)
    assert not provider.capabilities("unknown").verified and provider.price("unknown") is None


def test_your_own_overrides_beat_the_catalog() -> None:
    caps = ModelCapabilities(tools=True, input_modalities=("text", "image"))
    provider = style(catalog=acme_catalog(), capabilities={"text-only": caps}, prices={"text-only": Price(input=9, output=9)})

    assert provider.capabilities("text-only") is caps
    assert provider.price("text-only") == Price(input=9, output=9)
    assert provider.price("other") is None

    everywhere = style(capabilities=caps, prices=Price(input=1, output=1))

    assert everywhere.capabilities("a") is caps and everywhere.price("b") == Price(input=1, output=1)


def test_the_shipped_provider_classes_carry_their_catalog() -> None:
    assert OpenAIChatProvider.catalog is not None and OpenAIStyleProvider.catalog is None

    provider = OpenAIChatProvider(api_key="k")

    assert provider.capabilities("gpt-6-luna").vision and provider.price("gpt-6-luna") is not None
    assert not provider.capabilities("gpt-5-future").verified


# ------------------------------------------------------------ reasoning levels
def payload(provider: OpenAIStyleProvider, model: str, effort: str) -> dict[str, Any]:
    request = ChatRequest(messages="hi", model=model, reasoning=effort)

    return provider.build_payload(request, stream=False)


def test_a_models_own_reasoning_levels_replace_the_adapters_list() -> None:
    openai = OpenAIChatProvider(api_key="k")

    assert payload(openai, "gpt-6.1-sol", "max")["reasoning_effort"] == "max"
    assert payload(openai, "gpt-6-luna", "none")["reasoning_effort"] == "none"
    assert payload(openai, "gpt-6.1-sol", "xhigh")["reasoning_effort"] == "xhigh"

    with pytest.raises(UnsupportedParameterError, match="low, medium, high, xhigh, max"):
        payload(openai, "gpt-6.1-sol", "none")  # Sol has no "none"; Luna does


def test_models_the_catalog_does_not_list_keep_the_adapters_list() -> None:
    openai = OpenAIChatProvider(api_key="k")

    assert payload(openai, "some-older-model", "minimal")["reasoning_effort"] == "minimal"

    with pytest.raises(UnsupportedParameterError, match="minimal, low, medium, high"):
        payload(openai, "some-older-model", "max")


def test_moonshot_k3_takes_its_documented_levels() -> None:
    moonshot = MoonshotProvider(api_key="k")

    assert payload(moonshot, "kimi-k3", "max")["reasoning_effort"] == "max"

    with pytest.raises(UnsupportedParameterError):
        payload(moonshot, "kimi-k3", "medium")  # K3 accepts low, high or max


# ------------------------------------------------------------- the client
def test_the_client_refuses_what_the_catalog_says_the_model_cannot_do_before_calling() -> None:
    called: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        called.append(request)

        return httpx2.Response(500)

    provider = style(catalog=acme_catalog(), transport=httpx2.MockTransport(handler))
    llm = LLM("acme:text-only", settings=Settings(), providers={"acme": provider}, clock=FakeClock())
    picture = [HumanMessage([TextPart(text="what is this?"), ImagePart.from_url("http://x/y.png")])]

    with pytest.raises(UnsupportedFeatureError) as info:
        llm.chat(picture)

    assert "vision" in str(info.value) and called == []

    with pytest.raises(UnsupportedFeatureError, match="max_output_tokens"):
        llm.chat("hi", max_tokens=500)  # the model's limit is 100


def test_the_response_carries_a_cost_computed_from_the_catalog() -> None:
    provider = style(catalog=acme_catalog(), transport=reply(prompt_tokens=1_000, completion_tokens=100))
    llm = LLM("acme:text-only", settings=Settings(), providers={"acme": provider}, clock=FakeClock())
    response = llm.chat("hi")

    assert response.cost_usd == pytest.approx(0.0012)  # 1,000 x $1 + 100 x $2 per million


def test_cost_counts_toward_a_budget() -> None:
    provider = style(catalog=acme_catalog(), transport=reply(prompt_tokens=1_000_000, completion_tokens=0))
    llm = LLM("acme:text-only", settings=Settings(), providers={"acme": provider}, clock=FakeClock())
    budget = Budget(max_cost_usd=5.0)
    llm.chat("hi", context=RunContext(budget=budget, clock=FakeClock()))

    assert budget.cost_usd == pytest.approx(1.0)


def test_an_unpriced_model_has_no_cost_not_a_zero_cost() -> None:
    provider = style(transport=reply(prompt_tokens=10, completion_tokens=5))
    llm = LLM("acme:whatever", settings=Settings(), providers={"acme": provider}, clock=FakeClock())

    assert llm.chat("hi").cost_usd is None


def test_a_cost_the_provider_reports_is_not_recomputed() -> None:
    fake = FakeProvider([Reply("hi", usage=Usage(input_tokens=1_000_000, output_tokens=0, cost_usd=0.25))])
    settings = Settings.from_dict({"llm": {"models": [{"id": "priced", "model": "fake:m", "input_cost_per_mtok": 100, "output_cost_per_mtok": 100}]}})
    llm = LLM("priced", settings=settings, providers={"fake": fake}, clock=FakeClock())

    assert llm.chat("hi").cost_usd == 0.25


def test_config_prices_set_the_cost_when_the_provider_reports_none() -> None:
    fake = FakeProvider([Reply("hi", usage=Usage(input_tokens=1_000_000, output_tokens=0))])
    settings = Settings.from_dict({"llm": {"models": [{"id": "priced", "model": "fake:m", "input_cost_per_mtok": 3, "output_cost_per_mtok": 9}]}})
    llm = LLM("priced", settings=settings, providers={"fake": fake}, clock=FakeClock())

    assert llm.chat("hi").cost_usd == pytest.approx(3.0)


def test_config_prices_beat_the_catalog() -> None:
    provider = style(catalog=acme_catalog(), transport=reply(prompt_tokens=1_000_000, completion_tokens=0))
    settings = Settings.from_dict({"llm": {"models": [{"id": "cheap", "model": "acme:text-only", "input_cost_per_mtok": 0.5, "output_cost_per_mtok": 0.5}]}})
    llm = LLM("cheap", settings=settings, providers={"acme": provider}, clock=FakeClock())

    assert llm.chat("hi").cost_usd == pytest.approx(0.5)


def test_streamed_responses_are_priced_too() -> None:
    chunks = [
        {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 1_000, "completion_tokens": 100}},
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"}))
    llm = LLM("acme:text-only", settings=Settings(), providers={"acme": style(catalog=acme_catalog(), transport=transport)}, clock=FakeClock())
    stream = llm.stream("hi")
    list(stream)

    assert stream.response.cost_usd == pytest.approx(0.0012)


# ------------------------------------------------------------- credentials
def test_moonshot_and_huggingface_keys_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOONSHOT_API_KEY", "m-key")
    monkeypatch.setenv("HF_TOKEN", "hf-key")

    assert MoonshotProvider().api_key == "m-key"
    assert HuggingFaceProvider().api_key == "hf-key"


def test_a_provider_can_name_its_own_key_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    class Custom(OpenAIStyleProvider):
        default_name = "custom"
        default_base_url = "http://custom.test/v1"
        api_key_env = "CUSTOM_PROVIDER_KEY"

    monkeypatch.delenv("CUSTOM_PROVIDER_KEY", raising=False)

    with pytest.raises(MissingCredentialsError, match="CUSTOM_PROVIDER_KEY"):
        Custom()

    monkeypatch.setenv("CUSTOM_PROVIDER_KEY", "c")

    assert Custom().api_key == "c"


def test_every_provider_that_needs_a_key_has_a_conventional_variable() -> None:
    for name in provider_names():
        factory = get_provider_factory(name)

        if isinstance(factory, type) and issubclass(factory, BaseProvider) and factory is not OpenAIStyleProvider and factory.requires_api_key:
            assert factory.default_name in DEFAULT_API_KEY_ENV or factory.api_key_env, name


def test_chat_refuses_image_models_before_any_request() -> None:
    catalog = ModelCatalog.from_dict(
        {"provider": "acme", "models": {"pic": {"kind": "image", "unit_price": {"amount": 0.04, "unit": "image"}}}}
    )
    called: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        called.append(request)

        return httpx2.Response(500)

    provider = style(catalog=catalog, transport=httpx2.MockTransport(handler))
    llm = LLM("acme:pic", settings=Settings(), providers={"acme": provider}, clock=FakeClock())

    with pytest.raises(CapabilityMismatchError, match="image model"):
        llm.chat("hi")

    assert called == []
