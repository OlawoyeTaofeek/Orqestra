# src/orqestra/llm/providers/openrouter/config.py
"""Facts about openrouter that do not change per request: its address, how it differs from plain
OpenAI-style, and its model catalog (`models.json`, read the first time it is needed).

Provider-specific behaviour lives in the provider class; this file only holds the values.
"""

from __future__ import annotations

from orqestra.llm.capabilities import ModelCatalog

NAME = "openrouter"
BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"
MODELS_PATH = "/models"  # the live model list: price (dollars per token, as strings), context length, modalities
API_PREFIX = "/api/v1"  # `links.next` on the model list is relative to the host, so this prefix is stripped before reuse
MAX_PAGES = 20  # a hard stop when following `links.next`
SUPPORTS_TOP_K: bool = True

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])