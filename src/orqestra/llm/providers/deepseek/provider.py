# src/orqestra/llm/providers/deepseek/provider.py
"""DeepSeek's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.deepseek import config

__all__ = ["DeepSeekProvider"]


class DeepSeekProvider(OpenAIStyleProvider):
    """DeepSeek's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
    reasoning_efforts = config.REASONING_EFFORTS
