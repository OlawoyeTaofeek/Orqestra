# src/orqestra/llm/providers/groq/provider.py
"""Groq's OpenAI-compatible endpoint."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.groq import config

__all__ = ["GroqProvider"]


class GroqProvider(OpenAIStyleProvider):
    """Groq's OpenAI-compatible endpoint."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
    reasoning_efforts = config.REASONING_EFFORTS
    max_tokens_param = config.MAX_TOKENS_PARAM