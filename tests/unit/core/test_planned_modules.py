"""Planned modules fail clearly when imported, and no module is silently empty."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from orqestra.core.errors import FeatureNotBuiltError, ModuleNotBuiltError

PACKAGE = Path(__file__).resolve().parents[3] / "src" / "orqestra"

PLANNED = [
    "orqestra.flows.flow", "orqestra.memory", "orqestra.evaluation",
    "orqestra.runtime.journal", "orqestra.integrations.paystack", "orqestra.gateway", "orqestra.browser",
    "orqestra.cli.commands.run", "orqestra.ui.api.runs", "orqestra.llm.providers.azure_openai",
    "orqestra.llm.providers.cohere", "orqestra.observability.exporters.cloud",
]


@pytest.mark.parametrize("module", PLANNED)
def test_a_planned_module_fails_clearly(module: str) -> None:
    sys.modules.pop(module, None)

    with pytest.raises(ModuleNotBuiltError) as info:
        importlib.import_module(module)

    error = info.value
    assert isinstance(error, ImportError) and isinstance(error, FeatureNotBuiltError)  # `except ImportError` works
    assert "planned, not built yet" in str(error) and "ROADMAP.md" in str(error)
    assert error.stage and error.feature.startswith("orqestra.")


def test_built_packages_still_import() -> None:
    built = ("orqestra.knowledge", "orqestra.knowledge.stores", "orqestra.cli.main", "orqestra.cli.commands.traces", "orqestra.cli.commands.ui", "orqestra.ui", "orqestra.observability", "orqestra.llm.providers")

    for module in built:
        importlib.import_module(module)


def _raises_on_import(package: Path) -> bool:
    init = package / "__init__.py"
    return init.is_file() and "raise_not_built(" in init.read_text(encoding="utf-8")


def test_no_module_is_silently_empty() -> None:
    """An empty file that can be imported looks like a feature and does nothing. Allowed: the ``__init__.py`` of a
    built package, project templates, and files inside a package whose ``__init__`` raises ``ModuleNotBuiltError``."""
    silent = []

    for file in PACKAGE.rglob("*.py"):
        if file.stat().st_size or "templates" in file.parts or "__pycache__" in file.parts:
            continue

        inside_planned = any(_raises_on_import(parent) for parent in file.parents if PACKAGE in parent.parents)

        if file.name == "__init__.py" and not inside_planned and not _raises_on_import(file.parent):
            continue  # an ordinary package marker of a built package

        if not inside_planned:
            silent.append(file.relative_to(PACKAGE).as_posix())

    assert silent == [], f"empty modules that import silently: {silent}"
