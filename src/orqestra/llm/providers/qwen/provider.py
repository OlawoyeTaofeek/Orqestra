# src/orqestra/llm/providers/qwen/provider.py
"""Qwen on Alibaba Cloud Model Studio (DashScope), OpenAI-compatible mode (not yet exercised against the live API)."""

from __future__ import annotations

from typing import Any

from orqestra.core.errors import ConfigurationError
from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.qwen import config

__all__ = ["QwenProvider"]


class QwenProvider(OpenAIStyleProvider):
    """Qwen models through Alibaba Cloud's OpenAI-compatible endpoint (not yet exercised against the live API).

    Pick the region your key was created in: ``QwenProvider(region="intl")`` (Singapore, the default),
    ``"us"``, ``"cn"`` (Beijing) or ``"hk"``. A ``base_url`` overrides the region (for a workspace-dedicated
    address). Thinking mode is switched on with ``provider_options={"qwen": {"enable_thinking": True}}``.
    """

    default_name = config.NAME
    default_base_url = config.BASE_URL
    api_key_env = config.API_KEY_ENV
    catalog = config.CATALOG
    supports_embeddings = True

    def __init__(self, *, region: str | None = None, base_url: str | None = None, **kwargs: Any) -> None:
        if region is not None and region not in config.REGION_URLS:
            raise ConfigurationError(f"Unknown Qwen region '{region}'. Choose one of: {', '.join(config.REGION_URLS)}.")

        if base_url is None and region is not None:
            base_url = config.REGION_URLS[region]

        super().__init__(base_url=base_url, **kwargs)
