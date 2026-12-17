# src/orqestra/llm/providers/__init__.py
"""Provider packages, and the registration of the built-in ones.

Add your own with ``register_provider("acme", AcmeProvider)``; after that ``"acme:model-x"``
works anywhere a model reference does.
"""

from typing import Any

from orqestra.llm.capabilities import register_catalog
from orqestra.llm.providers._base import (
    BaseProvider,
    HttpTransport,
    OpenAIStyleProvider,
)
from orqestra.llm.providers.anthropic import AnthropicProvider
from orqestra.llm.providers.deepseek import DeepSeekProvider
from orqestra.llm.providers.fake import FakeProvider, Reply
from orqestra.llm.providers.fireworks import FireworksProvider
from orqestra.llm.providers.gemini import GeminiProvider
from orqestra.llm.providers.groq import GroqProvider
from orqestra.llm.providers.huggingface import HuggingFaceHub, HuggingFaceProvider
from orqestra.llm.providers.mistral import MistralProvider
from orqestra.llm.providers.moonshotai import MoonshotProvider
from orqestra.llm.providers.ollama import OllamaProvider
from orqestra.llm.providers.openai import OpenAIChatProvider, OpenAIResponsesProvider
from orqestra.llm.providers.openrouter import OpenRouterProvider
from orqestra.llm.providers.qwen import QwenProvider
from orqestra.llm.providers.together import TogetherProvider
from orqestra.llm.providers.xai import XAIProvider
from orqestra.llm.registry import (
    ProviderFactory,
    get_provider_factory,
    provider_names,
    register_provider,
    unregister_provider,
)


def _openai_factory(**kwargs: Any) -> BaseProvider:
    """``openai`` is the Responses API on OpenAI itself, and Chat Completions on any other ``base_url``.

    A config like ``{type: openai, base_url: http://gpu:8000/v1}`` (vLLM, LM Studio, DeepSeek ...) talks to servers
    that only have ``/chat/completions``, so it keeps going there.
    """
    base_url = kwargs.get("base_url")

    if base_url and "api.openai.com" not in str(base_url):
        return OpenAIChatProvider(**kwargs)

    return OpenAIResponsesProvider(**kwargs)


def _register_builtins() -> None:
    builtins: dict[str, ProviderFactory] = {
        "openai": _openai_factory,  # Responses API on OpenAI itself; Chat Completions on a custom base_url
        "openai_responses": OpenAIResponsesProvider,
        "openai_chat": OpenAIChatProvider,
        "fake": FakeProvider,
        "openai_style": OpenAIStyleProvider,
        "openai_compat": OpenAIStyleProvider,  # alias: reads naturally in `type:` of llm.yml
        "anthropic": AnthropicProvider,
        "deepseek": DeepSeekProvider,
        "fireworks": FireworksProvider,
        "gemini": GeminiProvider,
        "google": GeminiProvider,  # alias
        "groq": GroqProvider,
        "huggingface": HuggingFaceProvider,
        "mistral": MistralProvider,
        "moonshot": MoonshotProvider,
        "ollama": OllamaProvider,
        "openrouter": OpenRouterProvider,
        "qwen": QwenProvider,
        "dashscope": QwenProvider,  # alias
        "together": TogetherProvider,
        "xai": XAIProvider,
    }

    for name, factory in builtins.items():
        register_provider(name, factory, replace=True)

    # Each provider's models.json becomes findable by provider name (price_for, the router).
    for provider_class in (
        AnthropicProvider,
        DeepSeekProvider,
        FireworksProvider,
        GeminiProvider,
        GroqProvider,
        HuggingFaceProvider,
        MistralProvider,
        MoonshotProvider,
        OllamaProvider,
        OpenAIChatProvider,
        OpenRouterProvider,
        QwenProvider,
        TogetherProvider,
        XAIProvider,
    ):
        if provider_class.catalog is not None:
            register_catalog(
                provider_class.default_name, provider_class.catalog, replace=True
            )


_register_builtins()

__all__ = [
    "AnthropicProvider",
    "BaseProvider",
    "DeepSeekProvider",
    "FakeProvider",
    "FireworksProvider",
    "GeminiProvider",
    "GroqProvider",
    "HttpTransport",
    "HuggingFaceHub",
    "HuggingFaceProvider",
    "MistralProvider",
    "MoonshotProvider",
    "OllamaProvider",
    "OpenAIChatProvider",
    "OpenAIResponsesProvider",
    "OpenAIStyleProvider",
    "OpenRouterProvider",
    "QwenProvider",
    "Reply",
    "TogetherProvider",
    "XAIProvider",
    "get_provider_factory",
    "provider_names",
    "register_provider",
    "unregister_provider",
]
