# tests/unit/llm/test_capabilities.py
"""Tests for orqestra.llm.capabilities (the model catalog)."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from orqestra.catalog import (
    ModelCatalog,
    ModelInfo,
    Price,
    capabilities_for,
    catalog_names,
    get_catalog,
    model_info,
    register_catalog,
    unregister_catalog,
)
from orqestra.core.blocks import ImagePart, TextPart
from orqestra.core.errors import ConfigurationError
from orqestra.core.messages import HumanMessage
from orqestra.core.types import ChatRequest, ModelCapabilities


def data(models: dict[str, Any] | None = None, **top: Any) -> dict[str, Any]:
    return {"provider": "acme", "models": models if models is not None else {}, **top}


FULL: dict[str, Any] = {
    "name": "Acme One",
    "aliases": ["one"],
    "context_window": 1000,
    "max_output_tokens": 100,
    "capabilities": {"input_modalities": ["image"], "tools": True, "structured_output": False},
    "reasoning_efforts": ["Low", "HIGH"],
    "pricing": {"input": 1.0, "output": 2.0, "cached_input": 0.5},
}


def catalog(**models: Any) -> ModelCatalog:
    return ModelCatalog.from_dict(data(models or {"acme-one": FULL}))


# ----------------------------------------------------------------------- build
def test_a_described_model_becomes_capabilities_with_sensible_defaults() -> None:
    caps = catalog().capabilities("acme-one")

    assert caps.verified and caps.context_window == 1000 and caps.max_output_tokens == 100
    assert caps.input_modalities == ("text", "image") and caps.vision  # text is always readable
    assert caps.tools and caps.parallel_tools  # parallel_tools follows tools
    assert not caps.structured_output and not caps.json_mode  # json_mode follows structured_output
    assert caps.prompt_caching  # the price has a cached rate
    assert caps.temperature and caps.streaming and caps.system_messages


def test_explicit_values_beat_the_defaults() -> None:
    raw = {**FULL, "capabilities": {**FULL["capabilities"], "parallel_tools": False, "json_mode": True, "prompt_caching": False}}
    caps = catalog(m=raw).capabilities("m")

    assert not caps.parallel_tools and caps.json_mode and not caps.prompt_caching


def test_a_model_without_a_capabilities_block_is_unverified_but_keeps_its_limits() -> None:
    caps = catalog(m={"context_window": 5000, "max_output_tokens": 50}).capabilities("m")

    assert not caps.verified and caps.context_window == 5000 and caps.max_output_tokens == 50
    assert caps.problems(ChatRequest(messages=[HumanMessage([TextPart(text="hi"), ImagePart.from_url("http://x/y.png")])], model="m", max_tokens=10**9)) == []


def test_efforts_are_lowercased_and_the_info_is_complete() -> None:
    info = catalog().get("acme-one")

    assert info is not None and info.reasoning_efforts == ("low", "high") and info.described
    assert (info.context_window, info.max_output_tokens, info.name, info.provider) == (1000, 100, "Acme One", "acme")


# ------------------------------------------------------------------ validation
def test_a_missing_required_capability_is_an_error_not_a_silent_false() -> None:
    raw = {"capabilities": {"input_modalities": ["text"], "structured_output": True}}  # no "tools"

    with pytest.raises(ConfigurationError, match="tools"):
        catalog(m=raw)


def test_a_typo_in_a_key_is_caught_when_the_file_loads() -> None:
    raw = {"capabilities": {"input_modalities": ["text"], "tools": True, "structured_output": True, "toosl": True}}

    with pytest.raises(ConfigurationError, match="toosl"):
        catalog(m=raw)

    with pytest.raises(ConfigurationError):
        ModelCatalog.from_dict(data(extra_field=1))


def test_the_wrong_providers_file_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="Wrong file"):
        ModelCatalog.from_dict(data(), provider="groq")


def test_two_models_cannot_share_a_name() -> None:
    with pytest.raises(ConfigurationError, match="used by both"):
        catalog(a={"aliases": ["x"]}, b={"aliases": ["X"]})

    with pytest.raises(ConfigurationError, match="used by both"):
        catalog(a={}, b={"aliases": ["a"]})


def test_output_limit_cannot_exceed_the_context_window() -> None:
    with pytest.raises(ConfigurationError, match="max_output_tokens"):
        catalog(m={"context_window": 10, "max_output_tokens": 11})


# ---------------------------------------------------------------------- lookup
@pytest.mark.parametrize(
    "name",
    ["acme-one", "ACME-ONE", "  acme-one ", "one", "One", "acme-one-2026-08-01", "acme-one-20260801", "acme-one@2026-08-01", "one-2026-08-01"],
)
def test_names_match_by_id_alias_case_and_dated_snapshot(name: str) -> None:
    info = catalog().get(name)

    assert info is not None and info.id == "acme-one"


@pytest.mark.parametrize("name", ["acme", "acme-one-mini", "acme-one-v2", "acme-one-2411", "acme-two", ""])
def test_nothing_else_is_guessed(name: str) -> None:
    assert catalog().get(name) is None  # a wrong price is worse than none


def test_latest_tag_is_ignored_for_local_models() -> None:
    assert catalog(llama3={}).get("llama3:latest") is not None
    assert catalog(llama3={}).get("llama3:8b") is None


def test_unknown_models_are_unverified_and_unpriced() -> None:
    cat = catalog()

    assert not cat.capabilities("brand-new").verified
    assert cat.price("brand-new") is None
    assert cat.reasoning_efforts("brand-new") is None
    assert "brand-new" not in cat and "one" in cat and 5 not in cat  # type: ignore[comparison-overlap]


def test_unlisted_pricing_covers_unknown_and_unpriced_models() -> None:
    cat = ModelCatalog.from_dict(data({"priced": {"pricing": {"input": 1, "output": 1}}, "bare": {}}, unlisted_pricing={"input": 0, "output": 0}))

    assert cat.price("priced") == Price(input=1, output=1)
    assert cat.price("bare") == Price(input=0, output=0)
    assert cat.price("anything") == Price(input=0, output=0)


def test_reasoning_efforts_come_from_the_entry() -> None:
    cat = catalog(a={"reasoning_efforts": ["low"]}, b={})

    assert cat.reasoning_efforts("a") == ("low",)
    assert cat.reasoning_efforts("b") is None


def test_metadata() -> None:
    cat = ModelCatalog.from_dict(data(verified_on="2026-10-11", source="docs", notes="n"))

    assert cat.verified_on == date(2026, 10, 11) and cat.source == "docs" and cat.provider == "acme"


# ---------------------------------------------------------------------- change
def test_add_and_replace() -> None:
    cat = catalog()
    cat.add(ModelInfo(id="acme-two", provider="acme", aliases=("two",), pricing=Price(input=1, output=1)))

    assert cat.ids() == ["acme-one", "acme-two"] and len(cat) == 2 and cat.price("two") is not None
    assert [m.id for m in cat] == ["acme-one", "acme-two"]

    with pytest.raises(ConfigurationError, match="replace=True"):
        cat.add(ModelInfo(id="acme-two", provider="acme"))

    cat.add(ModelInfo(id="acme-two", provider="acme"), replace=True)

    assert cat.price("two") is None and len(cat) == 2  # swapped, not duplicated


def test_a_model_you_add_by_hand_can_carry_real_capabilities() -> None:
    caps = ModelCapabilities(tools=True, input_modalities=("text", "image"), context_window=8000)
    cat = ModelCatalog("acme", [ModelInfo(id="m", provider="acme", capabilities=caps)])

    assert cat.capabilities("m") is caps


# ----------------------------------------------------------------------- files
def test_from_file(tmp_path: Path) -> None:
    path = tmp_path / "models.json"
    path.write_text(json.dumps(data({"acme-one": FULL})))

    assert ModelCatalog.from_file(path).get("one") is not None
    assert ModelCatalog.from_file(path, provider="acme").provider == "acme"

    with pytest.raises(ConfigurationError, match="Wrong file"):
        ModelCatalog.from_file(path, provider="groq")


def test_unreadable_files_are_configuration_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")

    with pytest.raises(ConfigurationError, match="not valid JSON"):
        ModelCatalog.from_file(bad)

    with pytest.raises(ConfigurationError, match="Cannot read"):
        ModelCatalog.from_file(tmp_path / "missing.json")


def test_a_package_catalog_loads_on_first_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "acme_models_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "models.json").write_text(json.dumps(data({"acme-one": FULL})))
    monkeypatch.syspath_prepend(str(tmp_path))
    cat = ModelCatalog.from_package("acme", "acme_models_pkg")

    assert "not loaded yet" in repr(cat)
    assert cat.get("acme-one") is not None and "1 models" in repr(cat)

    sys.modules.pop("acme_models_pkg", None)


def test_a_broken_package_catalog_fails_when_used_not_when_imported() -> None:
    missing_package = ModelCatalog.from_package("acme", "no_such_package_here")
    missing_file = ModelCatalog.from_package("acme", "orqestra.llm", "nope.json")

    with pytest.raises(ConfigurationError, match="Cannot read"):
        missing_package.get("x")

    with pytest.raises(ConfigurationError, match="Cannot read"):
        missing_file.get("x")


# -------------------------------------------------------------------- registry
def test_registry_roundtrip() -> None:
    cat = catalog()

    try:
        register_catalog("Acme_Test", cat)

        assert get_catalog("acme_test") is cat and "acme_test" in catalog_names()
        assert model_info("ACME_TEST", "one") is not None and model_info("acme_test", "zzz") is None
        assert capabilities_for("acme_test", "one").vision

        with pytest.raises(ConfigurationError, match="already registered"):
            register_catalog("acme_test", cat)

        other = catalog(m={})
        register_catalog("acme_test", other, replace=True)

        assert get_catalog("acme_test") is other
    finally:
        unregister_catalog("acme_test")

    assert get_catalog("acme_test") is None
    unregister_catalog("acme_test")  # unknown names are ignored


def test_unknown_providers_are_unverified_not_rejected() -> None:
    assert not capabilities_for("nobody", "x").verified
    assert model_info("nobody", "x") is None


# ------------------------------------------------------------- non-chat models
IMAGE: dict[str, Any] = {
    "kind": "image",
    "name": "Pic",
    "unit_price": {"amount": 0.04, "unit": "megapixel", "detail": "28 steps"},
}


def mixed() -> ModelCatalog:
    return ModelCatalog.from_dict(data({"acme-one": FULL, "acme-pic": IMAGE, "acme-tts": {"kind": "tts"}}))


def test_non_chat_models_carry_a_unit_price_and_no_token_price() -> None:
    cat = mixed()
    info = cat.get("acme-pic")

    assert info is not None and info.kind == "image"
    assert cat.price("acme-pic") is None
    unit = cat.unit_price("acme-pic")
    assert unit is not None and unit.amount == 0.04 and unit.unit == "megapixel" and unit.detail == "28 steps"
    assert cat.unit_price("acme-one") is None


def test_models_and_ids_can_be_filtered_by_kind() -> None:
    cat = mixed()

    assert list(cat.ids(kind="image")) == ["acme-pic"]
    assert len(cat.models(kind="chat")) == 1 and len(cat.models()) == 3


@pytest.mark.parametrize(
    "bad",
    [
        {**IMAGE, "capabilities": {"tools": True, "structured_output": False, "input_modalities": ["text"]}},
        {**IMAGE, "pricing": {"input": 1.0, "output": 2.0}},
        {**IMAGE, "reasoning_efforts": ["low"]},
        {**FULL, "unit_price": {"amount": 1, "unit": "image"}},
        {**IMAGE, "unit_price": {"amount": 1, "unit": "bananas"}},
        {**IMAGE, "kind": "hologram"},
    ],
)
def test_the_chat_and_non_chat_fields_cannot_be_mixed(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError):
        ModelCatalog.from_dict(data({"x": bad}))
