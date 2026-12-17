# src/orqestra/llm/providers/xai/provider.py
"""xAI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider

__all__ = ["XAIProvider"]


class XAIProvider(OpenAIStyleProvider):
    """xAI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = "xai"
    default_base_url = "https://api.x.ai/v1"
