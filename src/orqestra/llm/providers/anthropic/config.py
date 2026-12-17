# src/orqestra/llm/providers/anthropic/config.py
"""Facts about Anthropic that do not change per request: its address, the API version header,
and what each Claude model accepts (`MODEL_TRAITS`). The model catalog (`models.json`) is read the
first time it is needed.

Source for the traits: Anthropic's thinking, effort and model pages, checked 2026-10-13. A model that
is not listed here (a brand-new release) gets no local checks and Anthropic has the final word.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from orqestra.llm.capabilities import ModelCatalog

NAME = "anthropic"
BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"
PATH = "/messages"

#: ``max_tokens`` is required by the API. This is used when the request sets none (capped by the model's limit).
DEFAULT_MAX_TOKENS = 16_000

#: Thinking levels that mean "turn thinking off" in ``reasoning=``.
OFF_LEVELS: frozenset[str] = frozenset({"off", "none", "disabled"})

#: Anthropic's beta header for file-id sources.
BETA_FILES = "files-api-2025-04-14"

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])

_ALL_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_PRE5_EFFORTS = ("low", "medium", "high", "max")


@dataclass(frozen=True)
class ModelTraits:
    """What one Claude model accepts.

    Attributes:
        sampling: Takes non-default ``temperature`` / ``top_p`` / ``top_k``. Newer models answer 400 to any.
        thinking: Thinking modes the model accepts: ``adaptive``, ``enabled`` (manual ``budget_tokens``),
            ``disabled``, ``between_tools`` (Sonnet 5.5: no up-front thinking, progress between tool calls).
        forced_tools: Accepts ``tool_choice`` of ``required`` / a named tool. Some models reject it on every request.
        efforts: The ``output_config.effort`` levels it takes (empty: the parameter is unsupported).
    """

    sampling: bool
    thinking: frozenset[str]
    forced_tools: bool
    efforts: tuple[str, ...]


_ADAPTIVE_ONLY = frozenset({"adaptive"})

#: Keyed by model id. Dated snapshots (``-20251001``) resolve to the base id.
MODEL_TRAITS: dict[str, ModelTraits] = {
    "claude-fable-5-1": ModelTraits(False, _ADAPTIVE_ONLY, False, _ALL_EFFORTS),
    "claude-fable-5": ModelTraits(False, _ADAPTIVE_ONLY, False, _ALL_EFFORTS),
    "claude-opus-5-5": ModelTraits(False, _ADAPTIVE_ONLY, False, _ALL_EFFORTS),
    "claude-opus-5": ModelTraits(
        False, frozenset({"adaptive", "disabled"}), True, _ALL_EFFORTS
    ),
    "claude-sonnet-5-5": ModelTraits(
        False, frozenset({"adaptive", "between_tools"}), False, _ALL_EFFORTS
    ),
    "claude-sonnet-5": ModelTraits(
        False, frozenset({"adaptive", "disabled"}), True, _ALL_EFFORTS
    ),
    "claude-haiku-5-5": ModelTraits(
        False, frozenset({"adaptive", "disabled"}), True, _ALL_EFFORTS
    ),
    "claude-opus-4-8": ModelTraits(
        False, frozenset({"adaptive", "disabled"}), True, _ALL_EFFORTS
    ),
    "claude-opus-4-7": ModelTraits(
        False, frozenset({"adaptive", "disabled"}), True, _ALL_EFFORTS
    ),
    "claude-opus-4-6": ModelTraits(
        True, frozenset({"adaptive", "enabled", "disabled"}), True, _PRE5_EFFORTS
    ),
    "claude-sonnet-4-6": ModelTraits(
        True, frozenset({"adaptive", "enabled", "disabled"}), True, _PRE5_EFFORTS
    ),
    "claude-opus-4-5": ModelTraits(
        True, frozenset({"enabled", "disabled"}), True, ("low", "medium", "high")
    ),
    "claude-sonnet-4-5": ModelTraits(
        True, frozenset({"enabled", "disabled"}), True, ()
    ),
    "claude-haiku-4-5": ModelTraits(True, frozenset({"enabled", "disabled"}), True, ()),
}

_SNAPSHOT = re.compile(r"-\d{8}$")


def traits_for(model: str) -> ModelTraits | None:
    """The traits of ``model``, or ``None`` when it is not a model we know (no local checks then)."""
    key = _SNAPSHOT.sub("", model.strip().lower())

    return MODEL_TRAITS.get(key)
