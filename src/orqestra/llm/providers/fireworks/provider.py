# src/orqestra/llm/providers/fireworks/provider.py
"""Fireworks AI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.fireworks import config

__all__ = ["FireworksProvider"]


class FireworksProvider(OpenAIStyleProvider):
    """Fireworks AI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
    supports_embeddings = True
    supports_top_k = config.SUPPORTS_TOP_K
