# src/orqestra/llm/providers/ollama/provider.py
"""A local (or remote) Ollama server through its OpenAI-compatible endpoint. Needs no API key."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.ollama import config

__all__ = ["OllamaProvider"]


class OllamaProvider(OpenAIStyleProvider):
    """A local (or remote) Ollama server through its OpenAI-compatible endpoint. Needs no API key."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
    supports_embeddings = True
    requires_api_key = config.REQUIRES_API_KEY
    reasoning_efforts = config.REASONING_EFFORTS
