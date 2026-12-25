# src/orqestra/llm/litellm_prices.py
"""Model prices from LiteLLM's public price list.

LiteLLM (https://github.com/BerriAI/litellm, MIT licence) keeps one JSON file with the price of thousands of models,
updated by its community several times a day. Orqestra reads that *data file*; it does not install or run the
``litellm`` package.

How it reaches you:

* **A snapshot ships with Orqestra** (``llm/data/litellm_prices.json``): only the providers Orqestra has, only the
  fields that matter for cost, with the upstream commit and date. It works offline. ``scripts/litellm_prices.py sync``
  refreshes it, and a weekly GitHub workflow opens a pull request with the changes for a person to review.
* **A newer copy on request**: ``oq.catalog.update_prices()`` downloads the current file, keeps the same fields, saves
  it under ``~/.orqestra/catalogs/`` and uses it from then on (also in later processes, while it is newer than the
  snapshot). Nothing is downloaded unless you call it.

Where it sits in the order of prices (see ``orqestra.llm.price_sources``): your own price first, then a provider's live
price list, then LiteLLM, then Orqestra's own ``models.json``. Every cost records which of them it came from
(``usage.price_source``) and the date of that price (``usage.price_checked_on``).

Conversion: LiteLLM gives US dollars per token; Orqestra's ``Price`` holds dollars per million tokens. Every cost field
is used: cache reads and writes (with the one-hour and extended lifetimes), audio and reasoning rates, long-prompt
steps, and the priority, flex, batch and other service tiers. Charges Orqestra cannot count (per image, per second, per
character) are recorded so the calls they apply to have an unknown cost rather than a low one. Only chat models with
both an input and an output price are used.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any

from orqestra.core.errors import ConfigurationError
from orqestra.llm.capabilities import ModelCatalog
from orqestra.llm.pricing import Price

__all__ = [
    "LITELLM_PROVIDERS",
    "LITELLM_SOURCE_URL",
    "LiteLLMPrices",
    "litellm_prices",
    "litellm_snapshot_from_upstream",
]

#: Where the upstream file lives.
LITELLM_SOURCE_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"

#: Orqestra provider name -> LiteLLM's ``litellm_provider`` value.
LITELLM_PROVIDERS: dict[str, str] = {
    "anthropic": "anthropic",
    "deepseek": "deepseek",
    "fireworks": "fireworks_ai",
    "gemini": "gemini",
    "groq": "groq",
    "mistral": "mistral",
    "moonshot": "moonshot",
    "ollama": "ollama",
    "openai": "openai",
    "openrouter": "openrouter",
    "qwen": "dashscope",
    "together": "together_ai",
    "xai": "xai",
}

_CHAT_MODES = frozenset({"chat", "responses"})

#: LiteLLM's per-token fields -> ``Price`` rates. Each may carry, in this order, a cache lifetime (``_above_1hr``,
#: ``_above_12hr``), a prompt size (``_above_200k_tokens``) and a service tier (``_priority``, ``_flex``,
#: ``_batches``, ``_ultrafast``, ``_decisions``).
_TOKEN_RATES = {
    "input_cost_per_token": "input",
    "output_cost_per_token": "output",
    "cache_read_input_token_cost": "cached_input",
    "explicit_cache_read_input_token_cost": "cached_input_explicit",
    "cache_creation_input_token_cost": "cache_write",
    "input_cost_per_audio_token": "audio_input",
    "cache_read_input_audio_token_cost": "cached_audio_input",
    "output_cost_per_audio_token": "audio_output",
    "output_cost_per_reasoning_token": "reasoning_output",
}
#: Another name for a cache read (DeepSeek's "cache hit").
_CACHE_READ_ALIASES = ("input_cost_per_token_cache_hit",)
#: Media billed per token at a rate the usage does not separate: harmless while it equals the text rate.
_MEDIA_TOKEN_RATES = {
    "input_cost_per_image_token": ("input", "image"),
    "input_cost_per_video_token": ("input", "video"),
    "output_cost_per_image_token": ("output", "output_image"),
    "output_cost_per_video_token": ("output", "output_video"),
}
#: Charges that are not per token: a call that incurs one has an unknown cost.
_UNIT_CHARGES = {
    "input_cost_per_image": "image",
    "output_cost_per_image": "output_image",
    "input_cost_per_audio_per_second": "audio",
    "input_cost_per_video_per_second": "video",
    "output_cost_per_video_per_second": "output_video",
    "input_cost_per_character": "character",
    "output_cost_per_character": "character",
}
#: Provider-hosted tools: priced by ``HOSTED_TOOL_PRICES``, not per model.
_HOSTED_TOOL_FIELDS = frozenset({"search_context_cost_per_query", "google_maps_grounding_cost_per_query", "code_interpreter_cost_per_session"})
_SERVICE_TIERS = {"batches": "batch", "priority": "priority", "flex": "flex", "ultrafast": "ultrafast", "decisions": "decisions"}
_FIELD = re.compile(
    r"^(?P<base>[a-z_]+?)(?:_above_(?P<life>1hr|12hr))?(?:_above_(?P<size>\d+)k_tokens)?(?:_(?P<tier>batches|priority|flex|ultrafast|decisions))?$"
)
_KEEP = ("mode", "source", "litellm_provider")
_SNAPSHOT_FILE = "litellm_prices.json"
_SNAPSHOT_PACKAGE = "orqestra.llm.data"
_FORMAT = 1


# ============================================================================
# CONVERSION
# ============================================================================


def _per_million(value: Any) -> float | None:
    """Dollars per token -> dollars per million tokens, without binary noise (1.5e-07 -> 0.15)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None

    return float(Decimal(str(value)) * 1_000_000)


def _is_cost_field(name: str) -> bool:
    return "cost" in name or name.endswith(("_per_token", "_per_image", "_per_second", "_per_character"))


def price_of(entry: Mapping[str, Any]) -> Price | None:
    """The ``Price`` of one LiteLLM entry, or ``None`` when it has no usable input and output price.

    Every cost field is accounted for, so nothing is priced on a rate that does not apply:

    * per-token rates, with their cache lifetime, prompt size and service tier, become ``Price`` rates;
    * a prompt-size step without both an input and an output rate ends the known range there
      (``valid_up_to_input_tokens``) instead of being dropped, which would under-charge long prompts;
    * a service tier without its own input and output rate is left out, so a call served on it has an unknown cost;
    * per-image, per-second and per-character charges, and media tokens billed differently from text, become
      ``unpriced_units``; a field Orqestra does not recognise makes every cost of that model unknown.
    """
    if entry.get("mode", "chat") not in _CHAT_MODES:
        return None

    # rates[tier][size][field]: tier "" is standard, size 0 is the base rate
    rates: dict[str, dict[int, dict[str, float]]] = {}
    unpriced: set[str] = set()

    for key, value in entry.items():
        if key in _KEEP or key in _HOSTED_TOOL_FIELDS or not _is_cost_field(key):
            continue

        match = _FIELD.match(key)
        base = match.group("base") if match else key

        if base in _UNIT_CHARGES:
            if isinstance(value, (int, float)) and value > 0:
                unpriced.add(_UNIT_CHARGES[base])
            continue

        if base in _MEDIA_TOKEN_RATES:
            if match and match.group("size") is None and match.group("tier") is None:
                text_field, unit = _MEDIA_TOKEN_RATES[base]
                text_key = "input_cost_per_token" if text_field == "input" else "output_cost_per_token"

                if value != entry.get(text_key):
                    unpriced.add(unit)
            continue

        rate = _per_million(value)

        if match is None or rate is None:
            unpriced.add(f"unrecognised:{key}")
            continue

        life, size, tier = match.group("life"), match.group("size"), match.group("tier")

        if base in _CACHE_READ_ALIASES:
            field = "cached_input_alias"
        elif base in _TOKEN_RATES:
            field = _TOKEN_RATES[base]
        else:
            unpriced.add(f"unrecognised:{key}")
            continue

        if life is not None:
            if field != "cache_write":
                unpriced.add(f"unrecognised:{key}")
                continue
            field = "cache_write_1h" if life == "1hr" else "cache_write_extended"

        tier_name = _SERVICE_TIERS[tier] if tier else ""
        rates.setdefault(tier_name, {}).setdefault(int(size) * 1000 if size else 0, {})[field] = rate

    standard = rates.pop("", {})
    base_rates = _resolve_aliases(standard.get(0, {}))

    if "input" not in base_rates or "output" not in base_rates:
        return None

    variants: dict[str, Price] = {}

    for name, by_size in sorted(rates.items()):
        variant = _build(by_size, standard_sizes=set(standard) - {0}, unpriced=unpriced)

        if variant is not None:
            variants[name] = variant

    try:
        price = _build(standard, standard_sizes=set(), unpriced=unpriced)
        return None if price is None else price.model_copy(update={"service_tiers": variants})
    except ValueError:  # a malformed upstream entry is skipped, not trusted
        return None


def _resolve_aliases(rates: Mapping[str, float]) -> dict[str, float]:
    """Fold the cache-read aliases into ``cached_input``; when they disagree, the cache rate is left unknown."""
    found = dict(rates)
    alias = found.pop("cached_input_alias", None)

    if alias is not None:
        if "cached_input" not in found:
            found["cached_input"] = alias
        elif found["cached_input"] != alias:
            del found["cached_input"]  # two different cache prices: charge at the input rate, as an upper bound

    return found


def _build(by_size: Mapping[int, Mapping[str, float]], *, standard_sizes: set[int], unpriced: set[str]) -> Price | None:
    """One ``Price`` (standard or a service tier) from its rates by prompt size."""
    base = _resolve_aliases(by_size.get(0, {}))

    if "input" not in base or "output" not in base:
        return None

    tiers: list[dict[str, Any]] = []
    limit: int | None = None
    # a tier that lacks a prompt-size step the standard price has: its long-prompt rate is not known
    sizes = sorted((set(by_size) - {0}) | standard_sizes)

    for size in sizes:
        step = _resolve_aliases(by_size.get(size, {}))

        if "input" not in step or "output" not in step:
            limit = size
            break

        tiers.append({"above_input_tokens": size, **step})

    try:
        return Price.model_validate(
            {**base, "tiers": tiers, "valid_up_to_input_tokens": limit, "unpriced_units": sorted(unpriced)}
        )
    except ValueError:
        return None


def _model_id(key: str, litellm_provider: str) -> str:
    """LiteLLM's key without its provider prefix: ``gemini/gemini-2.5-flash`` -> ``gemini-2.5-flash``."""
    prefix = f"{litellm_provider}/"

    return key.removeprefix(prefix)


def litellm_snapshot_from_upstream(
    data: Mapping[str, Any],
    *,
    commit: str | None = None,
    fetched_on: date | None = None,
    license_text: str | None = None,
) -> dict[str, Any]:
    """Keep what Orqestra uses from the upstream file: our providers, chat models with a price, and the price fields.

    The raw LiteLLM fields are kept as they are (not converted), so the snapshot can be compared line by line with
    upstream. ``price_of`` converts them when they are read.
    """
    wanted = {value: key for key, value in LITELLM_PROVIDERS.items()}
    models: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in sorted(LITELLM_PROVIDERS)}
    seen: dict[str, set[str]] = {name: set() for name in LITELLM_PROVIDERS}

    for key in sorted(data):  # sorted: the same upstream file always gives the same snapshot
        entry = data[key]

        if key == "sample_spec" or not isinstance(entry, Mapping):
            continue

        ours = wanted.get(str(entry.get("litellm_provider", "")))

        if ours is None or price_of(entry) is None:
            continue

        model = _model_id(key, LITELLM_PROVIDERS[ours])
        folded = model.casefold()

        if folded in seen[ours]:  # "gpt-4o" and "openai/gpt-4o": keep the first, they describe one model
            continue

        seen[ours].add(folded)
        models[ours][model] = {
            field: entry[field] for field in entry if field in ("mode", "source") or _is_cost_field(field)
        }

    return {
        "format": _FORMAT,
        "source": LITELLM_SOURCE_URL,
        "commit": commit,
        "fetched_on": (fetched_on or datetime.now(UTC).date()).isoformat(),
        "license": license_text or "MIT licence: https://github.com/BerriAI/litellm/blob/main/LICENSE",
        "models": models,
    }


# ============================================================================
# THE PRICE LIST
# ============================================================================


class LiteLLMPrices:
    """LiteLLM's prices for Orqestra's providers, looked up the way ``models.json`` is (ids, case, dated snapshots).

    >>> prices = LiteLLMPrices.shipped()
    >>> prices.price("openai", "gpt-4o-mini")
    Price(input=0.15, output=0.6, cached_input=0.075, ...)
    """

    def __init__(self, snapshot: Mapping[str, Any], *, origin: str = "<snapshot>") -> None:
        if snapshot.get("format") != _FORMAT or not isinstance(snapshot.get("models"), Mapping):
            raise ConfigurationError(f"{origin} is not a LiteLLM price snapshot Orqestra can read (format {snapshot.get('format')!r}).")

        self.origin = origin
        self.commit: str | None = snapshot.get("commit")
        self.source: str = str(snapshot.get("source") or LITELLM_SOURCE_URL)
        fetched = snapshot.get("fetched_on")
        self.fetched_on: date | None = date.fromisoformat(fetched) if isinstance(fetched, str) else None
        self._raw: dict[str, dict[str, dict[str, Any]]] = {
            str(provider): dict(entries) for provider, entries in snapshot["models"].items() if isinstance(entries, Mapping)
        }
        self._catalogs: dict[str, ModelCatalog] = {}
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- build
    @classmethod
    def shipped(cls) -> LiteLLMPrices:
        """The snapshot that ships with Orqestra."""
        origin = f"{_SNAPSHOT_PACKAGE}/{_SNAPSHOT_FILE}"

        try:
            text = resources.files(_SNAPSHOT_PACKAGE).joinpath(_SNAPSHOT_FILE).read_text(encoding="utf-8")
        except (OSError, ModuleNotFoundError) as exc:
            raise ConfigurationError(f"Cannot read the LiteLLM price snapshot {origin}: {exc}") from exc

        return cls(json.loads(text), origin=origin)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> LiteLLMPrices:
        file = Path(path)

        try:
            return cls(json.loads(file.read_text(encoding="utf-8")), origin=str(file))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"Cannot read the LiteLLM price snapshot {file}: {exc}") from exc

    # ------------------------------------------------------------------ read
    def catalog(self, provider: str) -> ModelCatalog | None:
        """The prices for ``provider`` as a ``ModelCatalog`` (prices only: no capabilities), or ``None``."""
        name = provider.strip().lower()
        entries = self._raw.get(name)

        if not entries:
            return None

        with self._lock:
            found = self._catalogs.get(name)

            if found is None:
                models: dict[str, Any] = {}

                for model, entry in entries.items():
                    price = price_of(entry)

                    if price is not None:
                        models[model] = {"pricing": price.model_dump(mode="json", exclude_defaults=True)}

                found = ModelCatalog.from_dict(
                    {
                        "provider": name,
                        "verified_on": self.fetched_on.isoformat() if self.fetched_on else None,
                        "source": f"{self.source}@{self.commit}" if self.commit else self.source,
                        "models": models,
                    },
                    provider=name,
                    origin=f"{self.origin} ({name})",
                )
                self._catalogs[name] = found

        return found

    def price(self, provider: str, model: str) -> Price | None:
        """LiteLLM's price for ``provider``'s ``model``, or ``None`` when it has none."""
        catalog = self.catalog(provider)

        if catalog is None or catalog.get(model) is None:  # unlisted: no fallback rate from LiteLLM
            return None

        return catalog.price(model)

    def providers(self) -> list[str]:
        return sorted(name for name, entries in self._raw.items() if entries)

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._raw.values())

    def __repr__(self) -> str:
        return f"LiteLLMPrices({len(self)} models, fetched_on={self.fetched_on}, commit={self.commit!r})"


# ============================================================================
# WHICH COPY IS IN USE
# ============================================================================

_active: LiteLLMPrices | None = None
_loaded = False
_state_lock = threading.Lock()


def cache_path() -> Path | None:
    """Where ``update_prices`` keeps the downloaded copy (``$ORQESTRA_HOME`` or ``~/.orqestra``), or ``None``."""
    home = os.environ.get("ORQESTRA_HOME")

    try:
        root = Path(home).expanduser() if home else Path.home() / ".orqestra"
    except RuntimeError:  # no home folder (some containers)
        return None

    return root / "catalogs" / _SNAPSHOT_FILE


def litellm_prices() -> LiteLLMPrices | None:
    """The LiteLLM prices in use: a downloaded copy newer than the snapshot, else the shipped snapshot.

    Returns ``None`` only if neither can be read; prices then come from the other sources.
    """
    global _active, _loaded

    with _state_lock:
        if _loaded:
            return _active

        candidates: list[LiteLLMPrices] = []

        try:
            candidates.append(LiteLLMPrices.shipped())
        except (ConfigurationError, ValueError):
            pass

        cached = cache_path()

        if cached is not None and cached.is_file():
            try:
                candidates.append(LiteLLMPrices.from_file(cached))
            except (ConfigurationError, ValueError):
                pass  # a damaged download never stops a call: the snapshot is used

        # the newest wins; on the same day the downloaded copy (listed last) wins, since it was fetched on request
        ranked = [(c.fetched_on or date.min, index, c) for index, c in enumerate(candidates)]
        _active = max(ranked, key=lambda item: (item[0], item[1]))[2] if ranked else None
        _loaded = True

        return _active


def use_litellm_prices(prices: LiteLLMPrices | None) -> None:
    """Use ``prices`` from now on (``None`` forgets the choice, so the next lookup reloads snapshot and cache)."""
    global _active, _loaded

    with _state_lock:
        _active = prices
        _loaded = prices is not None
