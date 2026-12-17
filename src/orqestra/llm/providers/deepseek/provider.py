# src/orqestra/llm/providers/deepseek/provider.py
"""DeepSeek's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider

__all__ = ["DeepSeekProvider"]


class DeepSeekProvider(OpenAIStyleProvider):
    """DeepSeek's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = "deepseek"
    default_base_url = "https://api.deepseek.com/v1"
    reasoning_efforts = ("low", "medium", "high")
