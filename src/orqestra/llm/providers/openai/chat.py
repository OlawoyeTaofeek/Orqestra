# src/orqestra/llm/providers/openai/chat.py
"""OpenAI through Chat Completions. The Responses API adapter will live next to this file (`responses.py`)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.openai import config

__all__ = ["OpenAIChatProvider"]


class OpenAIChatProvider(OpenAIStyleProvider):
    """OpenAI through Chat Completions. The Responses API adapter will live next to this file (`responses.py`)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
    supports_embeddings = True
    reasoning_efforts = config.REASONING_EFFORTS
    max_tokens_param = config.MAX_TOKENS_PARAM
    developer_role = config.DEVELOPER_ROLE
    reasoning_fields = config.REASONING_FIELDS
