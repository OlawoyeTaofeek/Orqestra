# src/orqestra/llm/providers/huggingface/config.py
"""Facts about huggingface that do not change per request: its address, how it differs from plain
OpenAI-style, and its model catalog (`models.json`, read the first time it is needed).

Provider-specific behaviour lives in the provider class; this file only holds the values.
"""

from __future__ import annotations

from orqestra.llm.capabilities import ModelCatalog

NAME = "huggingface"
BASE_URL = "https://router.huggingface.co/v1"  # Hugging Face's own OpenAI-compatible chat API (Inference Providers)
API_KEY_ENV = "HF_TOKEN"  # a fine-grained token with the "Make calls to Inference Providers" permission
MODELS_PATH = "/models"  # the live model list: backends with price, context length and tool support

#: Suffixes on a chat model name that choose the backend: "openai/gpt-oss-120b:cheapest", ":groq" ...
ROUTING_POLICIES: tuple[str, ...] = ("fastest", "cheapest", "preferred")

#: The Hub client (embeddings, images, video, speech) names the same choice "auto".
HUB_DEFAULT_PROVIDER = "auto"

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])
