# src/orqestra/llm/providers/mistral/provider.py
"""Mistral's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.mistral import config

__all__ = ["MistralProvider"]


class MistralProvider(OpenAIStyleProvider):
    """Mistral's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
    supports_embeddings = True
