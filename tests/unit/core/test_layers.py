"""The layer rule is checked, so the architecture cannot erode silently (scripts/check_layers.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[3]


def _checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_layers", ROOT / "scripts" / "check_layers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_layers"] = module
    spec.loader.exec_module(module)
    return module


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "orqestra"
    for name, text in files.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return root


def test_the_real_package_keeps_its_layers() -> None:
    assert _checker().check() == []


def test_a_lower_layer_importing_a_higher_one_is_caught(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        "core/__init__.py": "",
        "core/x.py": "def f():\n    from orqestra.agents import Agent  # lazy imports count too\n",
        "agents/__init__.py": "",
    })

    [problem] = _checker().check(root)

    assert "core/x.py:2" in problem and "'core' may not import 'orqestra.agents'" in problem


def test_the_facade_and_unknown_packages_are_refused(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        "core/__init__.py": "",
        "core/x.py": "import orqestra as oq\nfrom orqestra import errors\n",
        "errors.py": "",
        "newthing/__init__.py": "",
    })

    problems = _checker().check(root)

    assert any("newthing/: a package with no layer" in p for p in problems)
    assert sum("imports the facade" in p for p in problems) == 2


def test_nothing_may_import_a_planned_package(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"agents/__init__.py": "from orqestra.flows import x\n", "flows/__init__.py": ""})

    [problem] = _checker().check(root)

    assert "planned and not built" in problem
