# tests/unit/llm/providers/test_shipped_catalogs.py
"""Every ``models.json`` that ships with Orqestra must load, and say what it claims."""

from __future__ import annotations

from datetime import date

import pytest

from orqestra.catalog import ModelCatalog, catalog_names, get_catalog
from orqestra.llm.providers.deepseek import config as deepseek
from orqestra.llm.providers.fireworks import config as fireworks
from orqestra.llm.providers.groq import config as groq
from orqestra.llm.providers.huggingface import config as huggingface
from orqestra.llm.providers.mistral import config as mistral
from orqestra.llm.providers.moonshotai import config as moonshot
from orqestra.llm.providers.ollama import config as ollama
from orqestra.llm.providers.openai import config as openai
from orqestra.llm.providers.openrouter import config as openrouter
from orqestra.llm.providers.together import config as together
from orqestra.llm.providers.xai import config as xai

CONFIGS = [
    deepseek,
    fireworks,
    groq,
    huggingface,
    mistral,
    moonshot,
    ollama,
    openai,
    openrouter,
    together,
    xai,
]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: c.NAME)
def test_the_file_loads_and_is_registered_under_the_providers_name(
    config: object,
) -> None:
    catalog = config.CATALOG  # type: ignore[attr-defined]
    name = config.NAME  # type: ignore[attr-defined]

    assert isinstance(catalog, ModelCatalog) and catalog.provider == name
    assert get_catalog(name) is catalog
    assert catalog.verified_on is not None and catalog.verified_on <= date.today()
    assert catalog.source and name in catalog_names()


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: c.NAME)
def test_entries_are_consistent(config: object) -> None:
    catalog: ModelCatalog = config.CATALOG  # type: ignore[attr-defined]

    for info in catalog:
        assert info.id == info.id.strip() and info.provider == catalog.provider

        if info.capabilities.context_window and info.capabilities.max_output_tokens:
            assert (
                info.capabilities.max_output_tokens <= info.capabilities.context_window
            )

        if info.pricing is not None and info.pricing.cached_input is not None:
            assert info.pricing.cached_input <= info.pricing.input, (
                f"{info.id}: a cached read should not cost more than a fresh one"
            )

        if info.capabilities.verified:
            assert "text" in info.capabilities.input_modalities


def test_providers_without_verified_data_are_empty_rather_than_wrong() -> None:
    for config in (fireworks, huggingface, mistral, openrouter):
        assert len(config.CATALOG) == 0


def test_key_facts_are_where_the_docs_put_them() -> None:
    sol = openai.CATALOG.get("gpt-6.1-sol")

    assert sol is not None and sol.pricing is not None
    assert (sol.pricing.input, sol.pricing.output, sol.pricing.cached_input) == (
        2.0,
        10.0,
        0.1,
    )
    assert (
        sol.pricing.tiers[0].above_input_tokens == 272_000
        and sol.context_window == 1_050_000
    )
    assert sol.capabilities.supports("structured_output") and sol.capabilities.vision

    flash = deepseek.CATALOG.get(
        "deepseek-v4-flash"
    )  # the legacy name still bills as Flash

    assert (
        flash is not None and flash.id == "deepseek-flash" and flash.capabilities.vision
    )
    assert not flash.capabilities.structured_output and flash.capabilities.json_mode

    grok = xai.CATALOG.get("grok-4.7")

    assert (
        grok is not None
        and grok.pricing is not None
        and grok.pricing.valid_up_to_input_tokens == 200_000
    )
    assert xai.CATALOG.price("grok-4.7") is grok.pricing

    kimi = moonshot.CATALOG.get("kimi-k3")

    assert kimi is not None and kimi.reasoning_efforts == ("low", "high", "max")


def test_ollama_models_are_free_and_unverified() -> None:
    caps = ollama.CATALOG.capabilities("llama3.2:3b")

    assert not caps.verified
    price = ollama.CATALOG.price("llama3.2:3b")
    assert price is not None and price.is_free


def test_together_ids_keep_the_case_the_api_expects() -> None:
    info = together.CATALOG.get(
        "deepseek-ai/deepseek-v4.1-flash"
    )  # lookups ignore case ...

    assert (
        info is not None and info.id == "deepseek-ai/DeepSeek-V4.1-Flash"
    )  # ... the entry keeps the real spelling


def test_together_lists_every_serverless_model_kind() -> None:
    kinds: dict[str, int] = {}
    for info in together.CATALOG.models():
        kinds[info.kind] = kinds.get(info.kind, 0) + 1

    assert kinds == {"chat": 21, "image": 26, "video": 25, "tts": 6, "stt": 4}
    assert all(
        i.unit_price is not None and i.pricing is None
        for i in together.CATALOG.models()
        if i.kind != "chat"
    )
    assert all(
        i.unit_price is None for i in together.CATALOG.models() if i.kind == "chat"
    )


def test_openai_lists_every_current_model_kind() -> None:
    kinds: dict[str, int] = {}
    for info in openai.CATALOG.models():
        kinds[info.kind] = kinds.get(info.kind, 0) + 1

    assert kinds == {
        "chat": 24,
        "image": 3,
        "realtime": 6,
        "stt": 3,
        "embedding": 3,
        "moderation": 1,
    }
    assert all(
        i.unit_price is not None and i.pricing is None
        for i in openai.CATALOG.models()
        if i.kind != "chat"
    )
    assert not any(i.deprecated for i in openai.CATALOG.models())


def test_openai_deprecated_models_are_not_listed() -> None:
    for gone in (
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-pro",
        "o3",
        "o3-pro",
        "gpt-5.1",
        "gpt-4o-mini-tts",
        "whisper-1",
        "gpt-realtime-mini",
        "gpt-image-1",
    ):
        assert openai.CATALOG.get(gone) is None, gone


def test_openai_key_facts_for_the_newer_models() -> None:
    sol = openai.CATALOG.get("gpt-5.6")  # an alias of gpt-5.6-sol

    assert sol is not None and sol.id == "gpt-5.6-sol" and sol.pricing is not None
    assert (sol.pricing.input, sol.pricing.output, sol.pricing.cache_write) == (  # corrected 2026-12-19
        5.0,
        30.0,
        6.25,
    )
    assert (
        sol.pricing.tiers[0].above_input_tokens == 272_000
        and sol.pricing.tiers[0].output == 45.0
    )

    pro = openai.CATALOG.get("gpt-5.5-pro")

    assert (
        pro is not None
        and not pro.capabilities.streaming
        and pro.pricing is not None
        and pro.pricing.cached_input is None
    )

    snapshot = openai.CATALOG.get(
        "gpt-4o-2024-08-06"
    )  # a dated snapshot resolves to its model

    assert snapshot is not None and snapshot.id == "gpt-4o"

    astra = openai.CATALOG.get("gpt-6-astra")

    assert (
        astra is not None
        and astra.pricing is not None
        and astra.pricing.cache_write == 12.5
    )


def test_chat_refuses_openai_models_that_are_not_chat_models() -> None:
    import pytest

    from orqestra.core.errors import CapabilityMismatchError
    from orqestra.core.settings import Settings
    from orqestra.llm import LLM
    from orqestra.testing import FakeProvider

    fake = FakeProvider(name="openai")

    for model in (
        "gpt-realtime-2.1",
        "gpt-image-2.5-sunburst",
        "text-embedding-3-small",
        "gpt-transcribe",
    ):
        llm = LLM(f"openai:{model}", settings=Settings(), providers={"openai": fake})

        with pytest.raises(CapabilityMismatchError):
            llm.chat("hi")

    assert fake.calls == 0
