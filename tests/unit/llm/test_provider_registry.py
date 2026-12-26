# tests/unit/llm/test_provider_registry.py
"""Tests for orqestra.llm.registry."""

from __future__ import annotations

import pytest

from orqestra.core.errors import ProviderAlreadyRegisteredError, UnknownProviderError
from orqestra.providers import GroqProvider, get_provider_factory, provider_names, register_provider, unregister_provider
from orqestra.testing import FakeProvider


def test_builtins_are_registered() -> None:
    assert {
        "openai",
        "groq",
        "together",
        "ollama",
        "fake",
        "openai_compat",
        "openai_chat",
    } <= set(provider_names())
    assert get_provider_factory("Groq") is GroqProvider


def test_register_duplicate_and_replace() -> None:
    register_provider("acme_test", FakeProvider)

    try:
        with pytest.raises(ProviderAlreadyRegisteredError):
            register_provider("acme_test", FakeProvider)

        register_provider("acme_test", GroqProvider, replace=True)
        assert get_provider_factory("acme_test") is GroqProvider
    finally:
        unregister_provider("acme_test")

    with pytest.raises(UnknownProviderError) as info:
        get_provider_factory("acme_test")

    assert "groq" in info.value.available


def test_empty_name_rejected() -> None:
    with pytest.raises(ValueError):
        register_provider("  ", FakeProvider)


def test_every_provider_package_is_registered_with_its_conventional_name() -> None:
    from orqestra.providers import (
        DeepSeekProvider,
        FireworksProvider,
        HuggingFaceProvider,
        MistralProvider,
        MoonshotProvider,
        OllamaProvider,
        OpenAIResponsesProvider,
        OpenRouterProvider,
        TogetherProvider,
        XAIProvider,
    )

    expected = {
        "deepseek": DeepSeekProvider,
        "fireworks": FireworksProvider,
        "huggingface": HuggingFaceProvider,
        "mistral": MistralProvider,
        "moonshot": MoonshotProvider,
        "ollama": OllamaProvider,
        "openai_responses": OpenAIResponsesProvider,
        "openrouter": OpenRouterProvider,
        "together": TogetherProvider,
        "xai": XAIProvider,
    }

    for name, cls in expected.items():
        assert get_provider_factory(name) is cls

        if name != "openai_responses":
            assert cls.default_name == name

    assert OpenAIResponsesProvider.default_name == "openai"
