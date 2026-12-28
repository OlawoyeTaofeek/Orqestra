# src/orqestra/llm/providers/gemini/config.py
"""Facts about the Gemini API that do not change per request: its address, the key variables, and what
each Gemini model accepts (`MODEL_TRAITS`). The catalog (`models.json`) is read the first time it is needed.

Source for the traits: Google's thinking, Gemini 3 and "what's new" pages, checked 2026-10-13. A model that is
not listed here (a new release) gets no local checks and Google has the final word.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from orqestra.llm.capabilities import ModelCatalog

NAME = "gemini"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

#: Read in this order; the first one that is set wins.
KEY_ENVS: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

#: Values of ``reasoning=`` that mean "turn thinking off".
OFF_LEVELS: frozenset[str] = frozenset({"off", "none", "disabled"})

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])

_ALL_LEVELS = ("minimal", "low", "medium", "high")


@dataclass(frozen=True)
class ModelTraits:
    """What one Gemini model accepts.

    Attributes:
        sampling: Takes ``temperature`` / ``top_p`` / ``top_k``. Google deprecates them for Gemini 3.5 Flash-Lite,
            3.6, 3.7 and 3.8 Flash and all Gemini 4 models: in-range values are ignored without a warning, ``top_k``
            gets a 400, and Google says to remove them (https://aistudio.google.com/docs/whats-new-gemini-3.6, read
            2026-12-28). Orqestra refuses them before the call, so a ``temperature=0`` is never silently ignored.
        levels: ``thinkingConfig.thinkingLevel`` values (Gemini 3). Empty: the model uses a token budget instead.
        budget: Takes ``thinkingConfig.thinkingBudget`` (Gemini 2.5).
        budget_range: Allowed ``thinkingBudget`` range when Google documents one.
        off: How ``reasoning="off"`` is done: ``"minimal"`` (lowest level, which Google says may still think),
            ``"budget"`` (``thinkingBudget=0``), or ``None`` (the model cannot turn thinking off).
    """

    sampling: bool
    levels: tuple[str, ...]
    budget: bool
    budget_range: tuple[int, int] | None
    off: Literal["minimal", "budget"] | None


#: Keyed by model id.
MODEL_TRAITS: dict[str, ModelTraits] = {
    "gemini-3.8-flash": ModelTraits(
        False, ("low", "medium", "high"), False, None, None
    ),
    "gemini-3.6-flash": ModelTraits(False, _ALL_LEVELS, False, None, "minimal"),
    "gemini-3.5-flash-lite": ModelTraits(False, _ALL_LEVELS, False, None, "minimal"),
    "gemini-3.1-flash-lite": ModelTraits(True, _ALL_LEVELS, False, None, "minimal"),
    "gemini-3.1-pro-preview": ModelTraits(
        True, ("low", "medium", "high"), False, None, None
    ),
    "gemini-3.1-pro-preview-customtools": ModelTraits(
        True, ("low", "medium", "high"), False, None, None
    ),
    "gemini-3-flash-preview": ModelTraits(True, _ALL_LEVELS, False, None, "minimal"),
    "gemini-2.5-pro": ModelTraits(True, (), True, (128, 32768), None),
    "gemini-2.5-flash": ModelTraits(True, (), True, None, "budget"),
    "gemini-2.5-flash-lite": ModelTraits(True, (), True, None, "budget"),
}

_PREFIX = re.compile(r"^models/")


def model_id(model: str) -> str:
    """``model`` without the ``models/`` prefix Google's own examples sometimes use."""
    return _PREFIX.sub("", model.strip())


def traits_for(model: str) -> ModelTraits | None:
    """The traits of ``model``, or ``None`` when it is not a model we know (no local checks then)."""
    return MODEL_TRAITS.get(model_id(model).lower())
