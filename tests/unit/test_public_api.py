"""The public API is a promise: small at the top, complete in the modules, and old names say where they went."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import orqestra as oq
from orqestra._moved import MOVED

PACKAGE = Path(oq.__file__).parent
MODULES = [
    "catalog", "context", "errors", "events", "hooks", "llm", "media", "messages", "protocols", "providers", "routing",
    "serialization", "settings", "testing", "tools", "types",
]  # fmt: skip


def test_the_top_level_stays_small_and_real() -> None:
    assert len(oq.__all__) == len(set(oq.__all__)) <= 50
    assert [name for name in oq.__all__ if name not in vars(oq)] == []


@pytest.mark.parametrize("module", MODULES)
def test_every_module_is_reachable_from_the_package_and_complete(module: str) -> None:
    loaded = importlib.import_module(f"orqestra.{module}")

    assert getattr(oq, module) is loaded and loaded.__doc__
    assert [name for name in loaded.__all__ if not hasattr(loaded, name)] == []


@pytest.mark.parametrize("name", sorted(MOVED))
def test_a_moved_name_works_and_says_where_it_went(name: str) -> None:
    with pytest.warns(DeprecationWarning, match=f"orqestra.{name} moved to orqestra.{MOVED[name]}.{name};"):
        old = getattr(oq, name)

    assert old is getattr(importlib.import_module(f"orqestra.{MOVED[name]}"), name)


def test_a_wrong_name_is_an_ordinary_attribute_error() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'Lmm'"):
        _ = oq.Lmm
    with pytest.raises(ImportError):
        exec("from orqestra import Lmm")


def test_importing_and_using_the_package_warns_about_nothing() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exec("from orqestra import *", {})

    code = "import orqestra as oq; oq.LLM('fake:m', providers={'fake': oq.testing.FakeProvider(['ok'])}).chat('x')"
    done = subprocess.run([sys.executable, "-W", "error", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_the_inside_of_the_package_never_imports_the_public_modules() -> None:
    """``orqestra.errors`` is for users; inside, only ``orqestra.core.errors``, or imports become circular."""
    facades = {f"orqestra.{m}" for m in MODULES if (PACKAGE / f"{m}.py").exists()}
    wrong = []

    for path in PACKAGE.rglob("*.py"):
        if path == PACKAGE / "__init__.py" or "templates" in path.parts:
            continue

        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module in facades or node.module == "orqestra"):
                wrong.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")

    assert wrong == []
