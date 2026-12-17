# src/orqestra/llm/providers/_base/__init__.py
"""Building blocks shared by every provider adapter."""

from orqestra.llm.providers._base.base import BaseProvider
from orqestra.llm.providers._base.http import (
    HttpTransport,
    error_from_http,
    parse_retry_after,
)
from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider

__all__ = [
    "BaseProvider",
    "HttpTransport",
    "OpenAIStyleProvider",
    "error_from_http",
    "parse_retry_after",
]
