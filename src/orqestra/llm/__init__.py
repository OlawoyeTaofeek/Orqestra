# src/orqestra/llm/__init__.py
"""The model client and its stream objects.

Everything else about models has its own public module: adapters in ``orqestra.providers``, prices and what models
can do in ``orqestra.catalog``, retry and fallback in ``orqestra.routing``, embeddings and other media in
``orqestra.media``, and the fake provider in ``orqestra.testing``.
"""

from orqestra.llm.client import LLM
from orqestra.llm.model import Model
from orqestra.llm.streaming import ChatStream, SyncChatStream

__all__ = ["LLM", "ChatStream", "Model", "SyncChatStream"]


# Names this module re-exported before 0.1.0, and the public module each one lives in.
_HOMES: dict[str, str] = {
    "AnthropicProvider": "providers",
    "BaseProvider": "providers",
    "CHARS_PER_TOKEN": "routing",
    "Candidate": "routing",
    "DEFAULT_OUTPUT_TOKENS": "routing",
    "DeepSeekProvider": "providers",
    "Embedder": "media",
    "Estimate": "routing",
    "FakeProvider": "testing",
    "Fallback": "routing",
    "FireworksProvider": "providers",
    "GeminiProvider": "providers",
    "GroqProvider": "providers",
    "HealthSnapshot": "routing",
    "HealthTracker": "routing",
    "HttpTransport": "providers",
    "HuggingFaceHub": "providers",
    "HuggingFaceProvider": "providers",
    "ImageGenerator": "media",
    "MistralProvider": "providers",
    "ModelCatalog": "catalog",
    "ModelInfo": "catalog",
    "ModelKind": "catalog",
    "ModelListing": "catalog",
    "MoonshotProvider": "providers",
    "OllamaProvider": "providers",
    "OpenAIChatProvider": "providers",
    "OpenAIResponsesProvider": "providers",
    "OpenAIStyleProvider": "providers",
    "OpenRouterProvider": "providers",
    "Plan": "routing",
    "Price": "catalog",
    "PriceTier": "catalog",
    "PriceUnit": "catalog",
    "ProviderOffer": "catalog",
    "QwenProvider": "providers",
    "Reply": "testing",
    "Retry": "routing",
    "RetryOutcome": "routing",
    "Routing": "routing",
    "Speaker": "media",
    "TogetherProvider": "providers",
    "Transcriber": "media",
    "UnitPrice": "catalog",
    "VideoGenerator": "media",
    "XAIProvider": "providers",
    "apply_cost": "catalog",
    "as_entries": "settings",
    "capabilities_for": "catalog",
    "catalog_names": "catalog",
    "embed": "media",
    "estimate_input_tokens": "routing",
    "estimate_output_tokens": "routing",
    "estimate_request": "routing",
    "get_catalog": "catalog",
    "get_provider_factory": "providers",
    "image": "media",
    "media_provider_names": "media",
    "model_info": "catalog",
    "order_candidates": "routing",
    "parse_structured": "llm.structured",
    "plan_chain": "routing",
    "price_for": "catalog",
    "price_from_entry": "catalog",
    "provider_names": "providers",
    "register_catalog": "catalog",
    "register_media_provider": "media",
    "register_provider": "providers",
    "require_price": "catalog",
    "run_with_retry": "routing",
    "speak": "media",
    "transcribe": "media",
    "unregister_catalog": "catalog",
    "unregister_media_provider": "media",
    "unregister_provider": "providers",
    "video": "media",
}


def __getattr__(name: str) -> object:
    """Names that used to be re-exported here say where they live now."""
    if name in _HOMES:
        raise AttributeError(f"orqestra.llm.{name} is not exported here: import it from orqestra.{_HOMES[name]}.")

    raise AttributeError(f"module 'orqestra.llm' has no attribute {name!r}")
