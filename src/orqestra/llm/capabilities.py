# src/orqestra/llm/capabilities.py
"""What each model can do and costs: the model catalog.

Every provider package keeps a ``models.json`` next to its ``provider.py``. This module reads
those files, checks them strictly and answers three questions about a ``(provider, model)`` pair:

* ``capabilities(model)``: tools, vision, structured output, limits ... The client checks these
  *before* the network, so asking a text-only model to read an image fails at once with
  ``UnsupportedFeatureError`` (which the router treats as "try another model").
* ``price(model)``: its ``Price`` (see ``pricing.py``).
* ``reasoning_efforts(model)``: the thinking levels it accepts, where they differ per model.

>>> from orqestra.catalog import get_catalog
>>> catalog = get_catalog("openai")
>>> catalog.capabilities("gpt-6-luna").vision
True
>>> catalog.price("gpt-6-luna").input
0.1

Unknown models are never rejected
---------------------------------
A model the catalog has not heard of (a brand-new release, a custom vLLM deployment, any Ollama
model) gets ``ModelCapabilities.unverified()``: nothing is refused locally and the provider has the
final word. The same goes for a listed model whose entry has no ``capabilities`` block. Refusing a
request the model could have served is worse than letting the provider answer. Prices behave the
same way: no price means a ``None`` cost, never a guess.

The ``models.json`` format
--------------------------
::

    {
      "provider": "groq",                       // must match the folder's provider name
      "verified_on": "2026-10-11",              // when the entries were last checked against the provider
      "source": "https://...",                  // where they came from
      "unlisted_pricing": {"input": 0, "output": 0},   // optional: price of any model not listed (Ollama: free)
      "models": {
        "openai/gpt-oss-120b": {
          "name": "GPT-OSS 120B",
          "aliases": ["gpt-oss-120b"],
          "kind": "chat",                        // default; others: image, video, tts, stt, embedding, rerank, moderation
          "context_window": 131072,
          "max_output_tokens": 65536,
          "capabilities": {                      // leave the whole block out when the provider does not document it
            "input_modalities": ["text"],        // required
            "tools": true,                       // required
            "structured_output": true,           // required
            "regex_output": false,               // default false: true where the provider can constrain output with a regex (Together)
            "json_mode": true,                   // default: same as structured_output
            "parallel_tools": true,              // default: same as tools
            "reasoning": true,
            "temperature": true,
            "prompt_caching": false              // default: true when the price has a cached_input rate
          },
          "reasoning_efforts": ["low", "medium", "high"],
          "pricing": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
          "notes": "free text"
        },
        "black-forest-labs/FLUX.1.1-pro": {      // a non-chat model: a kind and a unit_price, nothing else
          "kind": "image",
          "unit_price": {"amount": 0.04, "unit": "megapixel"}
        }
      }
    }

``capabilities`` lists what you know: ``tools``, ``structured_output`` and ``input_modalities`` are
required so that leaving one out cannot silently switch a feature off. Unknown keys are errors, so a
typo is caught when the file loads, not when a request is refused.

Names are matched case-insensitively, through ``aliases``, and with a dated suffix removed
(``gpt-6-luna-2026-08-01`` finds ``gpt-6-luna``; ``llama3:latest`` finds ``llama3``). Nothing else is
guessed: ``gpt-6-luna-mini`` does not match ``gpt-6-luna``, because a wrong price is worse than none.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, model_validator

from orqestra.core.errors import ConfigurationError
from orqestra.core.models import OrqestraModel, format_validation_error
from orqestra.core.types import Modality, ModelCapabilities
from orqestra.llm.pricing import Price, UnitPrice

__all__ = [
    "ModelCatalog",
    "ModelInfo",
    "ModelKind",
    "capabilities_for",
    "catalog_names",
    "get_catalog",
    "model_info",
    "register_catalog",
    "unregister_catalog",
]

#: What a model is for. Only ``chat`` models can be used with ``LLM.chat``; the others are
#: recorded so the catalog describes everything a provider sells (and so a mix-up is caught).
ModelKind = Literal["chat", "image", "video", "tts", "stt", "embedding", "rerank", "moderation", "realtime"]

# A date stamped on a model name by the provider. 4-digit suffixes (mistral-large-2411) are
# distinct versions with their own entries, so they are deliberately not stripped.
_SNAPSHOT_SUFFIXES = (
    re.compile(r"[-@]\d{4}-\d{2}-\d{2}$"),
    re.compile(r"-\d{8}$"),
    re.compile(r":latest$"),
)


# ============================================================================
# THE FILE FORMAT (validated strictly)
# ============================================================================


class _RawCapabilities(OrqestraModel):
    input_modalities: tuple[Modality, ...]
    output_modalities: tuple[Modality, ...] = ("text",)
    tools: bool
    structured_output: bool
    regex_output: bool = False
    json_mode: bool | None = None
    parallel_tools: bool | None = None
    reasoning: bool = False
    streaming: bool = True
    temperature: bool = True
    system_messages: bool = True
    prompt_caching: bool | None = None


class _RawModel(OrqestraModel):
    kind: ModelKind = "chat"
    name: str | None = None
    aliases: tuple[str, ...] = ()
    context_window: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    capabilities: _RawCapabilities | None = None
    reasoning_efforts: tuple[str, ...] = ()
    pricing: Price | None = None
    unit_price: UnitPrice | None = None
    deprecated: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def _limits(self) -> _RawModel:
        if self.context_window and self.max_output_tokens and self.max_output_tokens > self.context_window:
            raise ValueError("max_output_tokens cannot exceed context_window.")

        if self.kind == "chat" and self.unit_price is not None:
            raise ValueError("A chat model is priced with 'pricing' (per million tokens), not 'unit_price'.")

        if self.kind != "chat":
            for field_name in ("capabilities", "pricing", "reasoning_efforts"):
                if getattr(self, field_name):
                    raise ValueError(f"'{field_name}' describes chat models; this one is kind '{self.kind}'. Use 'unit_price' for its price.")

        return self


class _RawFile(OrqestraModel):
    provider: str
    verified_on: date | None = None
    source: str | None = None
    notes: str | None = None
    unlisted_pricing: Price | None = None
    models: dict[str, _RawModel]


# ============================================================================
# ONE MODEL
# ============================================================================


class ModelInfo(OrqestraModel):
    """Everything the catalog knows about one model.

    Build one in code to describe a model the catalog lacks, then ``catalog.add(info)``.

    Attributes:
        id: The name the provider's API expects.
        provider: The provider's name.
        kind: What it is for (``chat``, ``image``, ``video``, ``tts``, ``stt``, ``embedding``, ``moderation``, ``realtime`` ...). Only ``chat`` models work with ``LLM.chat``.
        name: Display name.
        aliases: Other names that mean the same model (matched case-insensitively).
        capabilities: What it can do. ``ModelCapabilities.unverified()`` (with the limits filled in) when
            the provider documents no feature list.
        reasoning_efforts: Thinking levels it accepts; empty means "the adapter's default list".
        pricing: Its per-token rates (chat models), or ``None`` when unpriced.
        unit_price: Its price per image / video / minute ... (non-chat models).
        deprecated: The provider has announced its retirement.
        notes: Anything worth knowing (a price that changes above some prompt size, say).
    """

    id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    kind: ModelKind = "chat"
    name: str | None = None
    aliases: tuple[str, ...] = ()
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities.unverified)
    reasoning_efforts: tuple[str, ...] = ()
    pricing: Price | None = None
    unit_price: UnitPrice | None = None
    deprecated: bool = False
    notes: str | None = None

    @property
    def context_window(self) -> int | None:
        return self.capabilities.context_window

    @property
    def max_output_tokens(self) -> int | None:
        return self.capabilities.max_output_tokens

    @property
    def described(self) -> bool:
        """True when the provider's feature list is known (the catalog will refuse requests the model cannot serve)."""
        return self.capabilities.verified


def _build_info(provider: str, model_id: str, raw: _RawModel) -> ModelInfo:
    if raw.capabilities is None:
        capabilities = ModelCapabilities.unverified().evolve(
            context_window=raw.context_window, max_output_tokens=raw.max_output_tokens
        )
    else:
        c = raw.capabilities
        cached = raw.pricing is not None and raw.pricing.cached_input is not None
        capabilities = ModelCapabilities(
            context_window=raw.context_window,
            max_output_tokens=raw.max_output_tokens,
            input_modalities=c.input_modalities,
            output_modalities=c.output_modalities,
            tools=c.tools,
            parallel_tools=c.tools if c.parallel_tools is None else c.parallel_tools,
            json_mode=c.structured_output if c.json_mode is None else c.json_mode,
            structured_output=c.structured_output,
            regex_output=c.regex_output,
            reasoning=c.reasoning,
            streaming=c.streaming,
            temperature=c.temperature,
            system_messages=c.system_messages,
            prompt_caching=cached if c.prompt_caching is None else c.prompt_caching,
        )

    return ModelInfo(
        id=model_id,
        provider=provider,
        kind=raw.kind,
        name=raw.name,
        aliases=raw.aliases,
        capabilities=capabilities,
        reasoning_efforts=tuple(effort.strip().lower() for effort in raw.reasoning_efforts),
        pricing=raw.pricing,
        unit_price=raw.unit_price,
        deprecated=raw.deprecated,
        notes=raw.notes,
    )


# ============================================================================
# THE CATALOG
# ============================================================================


@dataclass(slots=True)
class _State:
    models: dict[str, ModelInfo] = field(default_factory=dict)
    index: dict[str, str] = field(default_factory=dict)
    unlisted_pricing: Price | None = None
    verified_on: date | None = None
    source: str | None = None
    notes: str | None = None


def _index(models: Iterable[ModelInfo], origin: str) -> tuple[dict[str, ModelInfo], dict[str, str]]:
    by_id: dict[str, ModelInfo] = {}
    index: dict[str, str] = {}

    for info in models:
        by_id[info.id] = info

        for key in (info.id, *info.aliases):
            folded = key.strip().casefold()
            owner = index.get(folded)

            if owner is not None and owner != info.id:
                raise ConfigurationError(f"{origin}: the name '{key}' is used by both '{owner}' and '{info.id}'.")

            index[folded] = info.id

    return by_id, index


def _parse(provider: str | None, data: object, origin: str) -> tuple[str, _State]:
    try:
        raw = _RawFile.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"{origin} is not a valid model catalog: {format_validation_error(exc)}") from exc

    name = raw.provider.strip().lower()

    if provider is not None and name != provider.strip().lower():
        raise ConfigurationError(f"{origin} describes provider '{raw.provider}' but was loaded for '{provider}'. Wrong file?")

    models, index = _index((_build_info(name, model_id, entry) for model_id, entry in raw.models.items()), origin)
    state = _State(models, index, raw.unlisted_pricing, raw.verified_on, raw.source, raw.notes)

    return name, state


class ModelCatalog:
    """The models of one provider: capabilities, prices and reasoning levels.

    Build one from a file (``ModelCatalog.from_file("my_models.json")``), from a dict, or in code and
    register it so providers and the router find it (``register_catalog("acme", catalog)``).
    The built-in catalogs load their ``models.json`` the first time they are used, not at import.
    """

    def __init__(
        self,
        provider: str,
        models: Iterable[ModelInfo] = (),
        *,
        unlisted_pricing: Price | None = None,
        verified_on: date | None = None,
        source: str | None = None,
    ) -> None:
        self.provider = provider.strip().lower()
        self._lock = threading.RLock()
        self._loader: Callable[[], _State] | None = None
        by_id, index = _index(models, f"catalog '{self.provider}'")
        self._state: _State | None = _State(by_id, index, unlisted_pricing, verified_on, source)

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, provider: str | None = None, origin: str = "<dict>") -> ModelCatalog:
        """Build from the ``models.json`` structure. Raises ``ConfigurationError`` when it is invalid."""
        name, state = _parse(provider, dict(data), origin)
        catalog = cls(name)
        catalog._state = state

        return catalog

    @classmethod
    def from_file(cls, path: str | Path, *, provider: str | None = None) -> ModelCatalog:
        """Build from a JSON file. The file's own ``provider`` is used unless you pass one to check against."""
        file = Path(path)

        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ConfigurationError(f"Cannot read the model catalog {file}: {exc.strerror or exc}") from exc
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"{file} is not valid JSON: {exc}") from exc

        return cls.from_dict(data, provider=provider, origin=str(file))

    @classmethod
    def from_package(cls, provider: str, package: str, filename: str = "models.json") -> ModelCatalog:
        """A catalog that reads ``filename`` from ``package`` on first use (how the built-in providers do it)."""
        origin = f"{package}/{filename}"

        def load() -> _State:
            try:
                text = resources.files(package).joinpath(filename).read_text(encoding="utf-8")
                data = json.loads(text)
            except (OSError, ModuleNotFoundError) as exc:
                raise ConfigurationError(f"Cannot read the model catalog {origin}: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise ConfigurationError(f"{origin} is not valid JSON: {exc}") from exc

            return _parse(provider, data, origin)[1]

        catalog = cls(provider)
        catalog._state = None
        catalog._loader = load

        return catalog

    # ---------------------------------------------------------------- loading
    def _load(self) -> _State:
        with self._lock:
            if self._state is None:
                assert self._loader is not None
                self._state = self._loader()

            return self._state

    # ------------------------------------------------------------------- read
    def get(self, model: str) -> ModelInfo | None:
        """The entry for ``model`` (id, alias or dated snapshot of either), or ``None``."""
        state = self._load()
        key = model.strip().casefold()
        found = state.index.get(key)

        if found is None:
            for pattern in _SNAPSHOT_SUFFIXES:
                stripped = pattern.sub("", key)

                if stripped != key and stripped in state.index:
                    found = state.index[stripped]
                    break

        return state.models[found] if found is not None else None

    def capabilities(self, model: str) -> ModelCapabilities:
        """What ``model`` can do; ``ModelCapabilities.unverified()`` when the catalog does not describe it."""
        info = self.get(model)

        return info.capabilities if info is not None else ModelCapabilities.unverified()

    def price(self, model: str) -> Price | None:
        """The model's price. A listed model without one, and an unlisted model, get ``unlisted_pricing`` (``None`` if unset)."""
        info = self.get(model)

        if info is not None and info.kind != "chat":
            return None  # not billed by the token: see unit_price()

        if info is not None and info.pricing is not None:
            return info.pricing

        return self._load().unlisted_pricing

    def unit_price(self, model: str) -> UnitPrice | None:
        """The per-image / per-video / per-minute price of a non-chat model, or ``None``."""
        info = self.get(model)

        return info.unit_price if info is not None else None

    def reasoning_efforts(self, model: str) -> tuple[str, ...] | None:
        """The thinking levels ``model`` accepts, or ``None`` when the catalog does not say."""
        info = self.get(model)

        return info.reasoning_efforts if info is not None and info.reasoning_efforts else None

    # ------------------------------------------------------------------ views
    @property
    def verified_on(self) -> date | None:
        """When the entries were last checked against the provider (prices go stale: check this)."""
        return self._load().verified_on

    @property
    def source(self) -> str | None:
        return self._load().source

    @property
    def unlisted_pricing(self) -> Price | None:
        return self._load().unlisted_pricing

    def models(self, kind: ModelKind | None = None) -> list[ModelInfo]:
        """All entries in file order, or only those of one ``kind`` (``catalog.models("image")``)."""
        return [m for m in self._load().models.values() if kind is None or m.kind == kind]

    def ids(self, kind: ModelKind | None = None) -> list[str]:
        return [m.id for m in self.models(kind)]

    # ----------------------------------------------------------------- change
    def add(self, info: ModelInfo, *, replace: bool = False) -> ModelCatalog:
        """Add (or, with ``replace=True``, swap) a model. Returns ``self``.

        Use it to describe a model the shipped catalog does not know yet.

        Raises:
            ConfigurationError: The id or an alias is already taken and ``replace`` is false.
        """
        with self._lock:
            state = self._load()
            kept = [m for m in state.models.values() if not (replace and m.id == info.id)]

            if not replace and info.id in state.models:
                raise ConfigurationError(f"Model '{info.id}' is already in the '{self.provider}' catalog. Pass replace=True to swap it.")

            state.models, state.index = _index([*kept, info], f"catalog '{self.provider}'")

        return self

    # ----------------------------------------------------------------- dunder
    def __contains__(self, model: object) -> bool:
        return isinstance(model, str) and self.get(model) is not None

    def __len__(self) -> int:
        return len(self._load().models)

    def __iter__(self) -> Iterator[ModelInfo]:
        return iter(self.models())

    def __repr__(self) -> str:
        loaded = "not loaded yet" if self._state is None else f"{len(self._state.models)} models"

        return f"ModelCatalog({self.provider!r}, {loaded})"


# ============================================================================
# REGISTRY
# ============================================================================

_CATALOGS: dict[str, ModelCatalog] = {}
_REGISTRY_LOCK = threading.RLock()


def register_catalog(name: str, catalog: ModelCatalog, *, replace: bool = False) -> None:
    """Make ``catalog`` the one for provider ``name`` (so ``price_for`` and the router can find it).

    Raises:
        ConfigurationError: A catalog is already registered under ``name`` and ``replace`` is false.
    """
    key = name.strip().lower()

    with _REGISTRY_LOCK:
        if key in _CATALOGS and not replace:
            raise ConfigurationError(f"A model catalog for '{key}' is already registered. Pass replace=True to swap it.")

        _CATALOGS[key] = catalog


def unregister_catalog(name: str) -> None:
    """Remove a catalog (unknown names are ignored)."""
    with _REGISTRY_LOCK:
        _CATALOGS.pop(name.strip().lower(), None)


def get_catalog(name: str) -> ModelCatalog | None:
    """The catalog registered for provider ``name``, or ``None``."""
    return _CATALOGS.get(name.strip().lower())


def catalog_names() -> list[str]:
    """Providers that have a catalog."""
    with _REGISTRY_LOCK:
        return sorted(_CATALOGS)


def model_info(provider: str, model: str) -> ModelInfo | None:
    """The catalog entry for ``provider``'s ``model``, or ``None``."""
    catalog = get_catalog(provider)

    return catalog.get(model) if catalog is not None else None


def capabilities_for(provider: str, model: str) -> ModelCapabilities:
    """What ``provider``'s ``model`` can do; ``unverified`` when nothing is known (so nothing is rejected)."""
    catalog = get_catalog(provider)

    return catalog.capabilities(model) if catalog is not None else ModelCapabilities.unverified()
