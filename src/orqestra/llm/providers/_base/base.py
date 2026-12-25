# src/orqestra/llm/providers/_base/base.py
"""``BaseProvider``: the common skeleton of every provider adapter.

An adapter turns a neutral ``ChatRequest`` into a provider's wire format and the
reply back into a ``ChatResponse``. This base class holds what is the same for
all of them: connection settings, credentials, capability lookup and cleanup.

To write an adapter, subclass it and implement ``chat`` and ``stream``::

    class MyProvider(BaseProvider):
        default_base_url = "https://api.example.com/v1"

        async def chat(self, request): ...
        def stream(self, request): ...
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from typing import Any, ClassVar

import httpx2

from orqestra.core.errors import (
    ConfigurationError,
    InvalidRequestError,
    MissingCredentialsError,
)
from orqestra.core.events import StreamEvent
from orqestra.core.settings import DEFAULT_API_KEY_ENV
from orqestra.core.types import ChatRequest, ChatResponse, ModelCapabilities
from orqestra.llm.capabilities import ModelCatalog, ModelInfo
from orqestra.llm.price_sources import PriceLookup, shared_price, yours
from orqestra.llm.pricing import Price
from orqestra.llm.providers._base.http import HttpTransport

__all__ = ["BaseProvider"]


class BaseProvider(ABC):
    """Shared behaviour of provider adapters.

    Args:
        name: Provider name used in events and errors (default: the class's ``default_name``).
        api_key: Credential. When omitted, the provider's conventional environment variable is used.
        base_url: API root (default: the class's ``default_base_url``).
        timeout: Default seconds per request.
        headers: Extra headers for every request.
        options: Adapter-specific settings.
        transport: An ``httpx2`` transport replacing the network (tests).
        capabilities: Per-model overrides, ``{"model-name": ModelCapabilities(...)}``, or a single
            ``ModelCapabilities`` applied to every model. Beats the catalog.
        prices: Per-model overrides, ``{"model-name": Price(...)}``, or a single ``Price`` for every model.
            Beats the catalog.
        catalog: Model catalog to use instead of the class's ``catalog`` (see ``capabilities.py``).

    Class attributes a provider sets:
        default_name, default_base_url, requires_api_key: identity and connection defaults.
        api_key_env: Environment variable that holds the key (default: the one in ``DEFAULT_API_KEY_ENV``).
        catalog: The provider's ``ModelCatalog`` (its ``models.json``); ``None`` means no model is described.
    """

    default_name: str = "provider"
    default_base_url: str | None = None
    requires_api_key: bool = True
    api_key_env: str | None = None
    catalog: ClassVar[ModelCatalog | None] = None

    def __init__(
        self,
        *,
        name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        headers: Mapping[str, str] | None = None,
        options: Mapping[str, Any] | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        capabilities: Mapping[str, ModelCapabilities] | ModelCapabilities | None = None,
        prices: Mapping[str, Price] | Price | None = None,
        catalog: ModelCatalog | None = None,
    ) -> None:
        self._name = name or self.default_name
        self.options: dict[str, Any] = dict(options or {})
        self.timeout = timeout
        self._capabilities = capabilities
        self._prices = prices
        self._catalog = catalog if catalog is not None else type(self).catalog
        self.api_key = api_key or self._key_from_environment()

        if self.requires_api_key and not self.api_key:
            raise MissingCredentialsError(provider=self._name, env_var=self._key_variable() or "")

        root = base_url or self.default_base_url

        if not root:
            raise ConfigurationError(f"Provider '{self._name}' needs a base_url.")

        self.base_url = root.rstrip("/")
        self.http = HttpTransport(
            self.base_url,
            headers={**self.auth_headers(), **dict(headers or {})},
            timeout=timeout,
            provider=self._name,
            transport=transport,
        )

    # ------------------------------------------------------------ identity
    @property
    def name(self) -> str:
        return self._name

    def _key_variable(self) -> str | None:
        return self.api_key_env or DEFAULT_API_KEY_ENV.get(self.default_name)

    def _key_from_environment(self) -> str | None:
        variable = self._key_variable()

        return os.environ.get(variable) if variable else None

    def auth_headers(self) -> dict[str, str]:
        """Headers that authenticate requests. The default is ``Authorization: Bearer <key>``."""
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    # ------------------------------------------- capabilities, prices, levels
    def capabilities(self, model: str) -> ModelCapabilities:
        """What ``model`` can do: your override, else the catalog, else ``unverified`` (nothing rejected locally)."""
        caps = self._capabilities

        if isinstance(caps, ModelCapabilities):
            return caps

        if caps is not None and model in caps:
            return caps[model]

        return self._catalog.capabilities(model) if self._catalog is not None else ModelCapabilities.unverified()

    def model_info(self, model: str) -> ModelInfo | None:
        """The catalog entry for ``model`` (its kind, limits, price), or ``None`` when it is not listed."""
        return self._catalog.get(model) if self._catalog is not None else None

    def price(self, model: str) -> Price | None:
        """What ``model`` costs, or ``None`` (unpriced). ``priced`` also says where the price came from."""
        return self.priced(model).price

    def priced(self, model: str) -> PriceLookup:
        """``model``'s price and its source: your override, else the shared lists (LiteLLM, then ``models.json``;
        see ``orqestra.llm.price_sources``)."""
        override = self._override_price(model)

        return override if override.price is not None else self.shared_price(model)

    def _override_price(self, model: str) -> PriceLookup:
        prices = self._prices

        if isinstance(prices, Price):
            return yours(prices)

        return yours(prices.get(model) if prices is not None else None)

    def shared_price(self, model: str) -> PriceLookup:
        """The price from the shared lists for this provider (``default_name`` picks its LiteLLM entries)."""
        return shared_price(self.default_name, model, self._catalog)

    def catalog_reasoning_efforts(self, model: str) -> tuple[str, ...] | None:
        """The thinking levels the catalog lists for ``model``, or ``None`` when it lists none."""
        return self._catalog.reasoning_efforts(model) if self._catalog is not None else None

    # ------------------------------------------------------------- contract
    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Send one request and return the complete response."""

    @abstractmethod
    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Stream the response as neutral events (implement as an ``async def`` generator)."""

    async def aclose(self) -> None:
        """Release network resources."""
        await self.http.aclose()

    # -------------------------------------------------------------- helpers
    def require_model(self, request: ChatRequest) -> str:
        """The request's model, or an error saying a model is needed."""
        if not request.model:
            raise InvalidRequestError("This request has no model.", provider=self._name)

        return request.model

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self._name!r}, base_url={self.base_url!r})"
