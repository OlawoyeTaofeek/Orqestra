# src/orqestra/llm/routing/target.py
"""A resolved model: what the client needs to call it."""

from __future__ import annotations

from datetime import date
from typing import Any

from orqestra.core.protocols import Provider
from orqestra.core.types import ModelCapabilities
from orqestra.llm.pricing import Price

__all__ = ["Target"]


class Target:
    """A model ready to be called.

    Attributes:
        provider: The provider instance to call.
        provider_name: Its name (``"openai"``, ``"together"`` ...).
        model: The model name that provider expects.
        defaults: Request fields set for this model in the settings (temperature, max_tokens ...).
        capabilities: What the model can do, used to skip models that cannot serve a request.
        price: Its rates, or ``None`` when unknown.
        id: The model id from the settings, or ``None`` for an ad-hoc ``provider:model``.
        price_source: Where ``price`` came from (``"yours"``, ``"live"``, ``"litellm"``, ``"catalog"``), or ``None``.
        price_checked_on: When that price was last checked or fetched, or ``None``.
    """

    __slots__ = (
        "capabilities",
        "defaults",
        "id",
        "model",
        "price",
        "price_checked_on",
        "price_source",
        "provider",
        "provider_name",
    )

    def __init__(
        self,
        provider: Provider,
        provider_name: str,
        model: str,
        defaults: dict[str, Any],
        capabilities: ModelCapabilities,
        price: Price | None,
        id: str | None = None,
        *,
        price_source: str | None = None,
        price_checked_on: date | None = None,
    ) -> None:
        self.provider = provider
        self.provider_name = provider_name
        self.model = model
        self.defaults = defaults
        self.capabilities = capabilities
        self.price = price
        self.id = id
        self.price_source = price_source
        self.price_checked_on = price_checked_on

    @property
    def label(self) -> str:
        """``provider:model``, the form used in errors and events."""
        return f"{self.provider_name}:{self.model}"

    def __repr__(self) -> str:
        return f"Target({self.label!r})"
