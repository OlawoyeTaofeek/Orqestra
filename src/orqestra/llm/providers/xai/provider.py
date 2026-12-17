# src/orqestra/llm/providers/xai/provider.py
"""xAI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.xai import config

__all__ = ["XAIProvider"]


class XAIProvider(OpenAIStyleProvider):
    """xAI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
