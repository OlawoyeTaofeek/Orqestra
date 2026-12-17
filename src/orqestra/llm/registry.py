# src/orqestra/llm/registry.py
"""Provider registry: names -> adapter classes.

Built-in providers are registered when ``orqestra.llm`` is imported. Add your own
with ``register_provider("acme", AcmeProvider)``; after that ``"acme:model-x"``
works anywhere a model reference does.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from orqestra.core.errors import ProviderAlreadyRegisteredError, UnknownProviderError
from orqestra.core.protocols import Provider

__all__ = ["get_provider_factory", "provider_names", "register_provider", "unregister_provider"]

ProviderFactory = Callable[..., Provider]

_lock = threading.RLock()
_factories: dict[str, ProviderFactory] = {}


def register_provider(name: str, factory: ProviderFactory, *, replace: bool = False) -> None:
    """Make ``name`` resolvable. ``factory`` is called with ``api_key``, ``base_url``, ``timeout``,
    ``headers`` and ``options`` keyword arguments and returns a provider.

    Raises:
        ProviderAlreadyRegisteredError: The name is taken and ``replace`` is false.
    """
    key = name.strip().lower()

    if not key:
        raise ValueError("A provider name cannot be empty.")

    with _lock:
        if key in _factories and not replace:
            raise ProviderAlreadyRegisteredError(name=key, kind="provider")

        _factories[key] = factory


def unregister_provider(name: str) -> None:
    """Remove a provider (unknown names are ignored)."""
    with _lock:
        _factories.pop(name.strip().lower(), None)


def provider_names() -> list[str]:
    """Registered provider names, sorted."""
    with _lock:
        return sorted(_factories)


def get_provider_factory(name: str) -> Any:
    """The factory registered as ``name``.

    Raises:
        UnknownProviderError: Nothing is registered under that name.
    """
    key = name.strip().lower()

    with _lock:
        factory = _factories.get(key)

    if factory is None:
        raise UnknownProviderError(name=key, kind="provider", available=provider_names())

    return factory
