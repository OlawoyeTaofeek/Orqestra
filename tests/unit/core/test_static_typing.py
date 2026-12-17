"""Guards that keep the static (editor / type-checker) view in sync with runtime."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import orqestra as oq
import orqestra.core as core
from orqestra.core import types as types_module

ROOT = Path(__file__).resolve().parents[3]
CLASSES_WITH_STATIC_INIT = [
    oq.ChatRequest, oq.ChatResponse, oq.EmbeddingRequest, oq.EmbeddingResponse,
]


def _static_init_params(cls: type) -> list[str]:
    tree = ast.parse(Path(types_module.__file__).read_text())
    klass = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls.__name__)

    for node in klass.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            init = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
            return [a.arg for a in init.args.kwonlyargs]

    raise AssertionError(f"{cls.__name__} has no TYPE_CHECKING __init__")


@pytest.mark.parametrize("cls", CLASSES_WITH_STATIC_INIT, ids=lambda c: c.__name__)
def test_static_init_lists_exactly_the_model_fields(cls):
    assert sorted(_static_init_params(cls)) == sorted(cls.model_fields)


def test_exports_are_literal_and_in_sync():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "sync_exports.py"), "--check"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_exported_name_resolves():
    assert [n for n in oq.__all__ if not hasattr(oq, n)] == []
    assert set(core.__all__) <= set(oq.__all__) and len(set(oq.__all__)) == len(oq.__all__)


def test_toolcall_roundtrips_through_inherited_json_methods():
    # ToolCall must not shadow OrqestraModel.from_json (it once did).
    call = oq.ToolCall.from_arguments("f", '{"a": 1}', id="c1")
    assert oq.ToolCall.from_json(call.to_json()) == call
    assert oq.ToolCall.from_dict(call.to_dict()) == call


def test_mypy_strict_is_clean(tmp_path):
    pytest.importorskip("mypy")
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", "--cache-dir", str(tmp_path / "mypy"), str(ROOT / "src" / "orqestra")],
        capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert result.returncode == 0, result.stdout
