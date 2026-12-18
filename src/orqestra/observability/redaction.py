"""Keep secrets out of traces.

Two passes, applied to every attribute before a span is stored or sent:

* by name: values under keys such as ``api_key``, ``authorization`` or ``password`` become ``[REDACTED]``
  (``settings.telemetry.redact_keys``);
* by shape: strings that look like a credential (provider keys, bearer tokens, GitHub, Slack and AWS keys) are
  masked wherever they appear, even inside free text such as a tool's output or a model's reply.

Neither pass can find every secret; content capture stays off by default for that reason (only previews are kept).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from orqestra.core.serialization import redact as redact_keys

__all__ = ["DEFAULT_KEYS", "SECRET_PATTERNS", "mask_secrets", "scrub"]

#: Field names whose values are always masked (case-insensitive).
DEFAULT_KEYS: tuple[str, ...] = (
    "authorization",
    "api_key",
    "apikey",
    "x-api-key",
    "password",
    "secret",
    "token",
    "access_token",
    "refresh_token",
    "client_secret",
    "private_key",
)

#: Credential shapes masked inside any string.
SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}"),  # OpenAI, Anthropic
    re.compile(r"\btvly-[A-Za-z0-9_\-]{12,}"),  # Tavily
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}"),  # Google
    re.compile(r"\blsv2_[A-Za-z0-9_]{20,}"),  # LangSmith
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),  # GitHub
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),  # Slack
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),  # Stripe, Paystack style
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-~+/]{16,}=*"),  # Authorization: Bearer ...
)

MASK = "[REDACTED]"


def mask_secrets(text: str) -> str:
    """``text`` with every credential-shaped substring replaced by ``[REDACTED]``."""
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(MASK, text)

    return text


def scrub(value: Any, *, keys: Iterable[str] = DEFAULT_KEYS, max_chars: int | None = None) -> Any:
    """A copy of a JSON-like ``value`` with secrets masked by name and by shape, strings cut to ``max_chars``."""
    named = redact_keys(value, keys=tuple(keys), mask=MASK, max_chars=max_chars)

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            return mask_secrets(node)

        if isinstance(node, Mapping):
            return {key: walk(item) for key, item in node.items()}

        if isinstance(node, list | tuple):
            return [walk(item) for item in node]

        return node

    return walk(named)
