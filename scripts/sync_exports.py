"""Regenerate the literal ``__all__`` lists in ``orqestra/core/__init__.py`` and ``orqestra/__init__.py``.

Type checkers (mypy, Pylance/pyright) cannot evaluate a computed ``__all__``, so
``oq.ChatRequest`` would show as unknown in editors. The lists are therefore
written out literally. Run this after adding a module or a public name::

    uv run python scripts/sync_exports.py          # rewrite
    uv run python scripts/sync_exports.py --check  # fail if out of date (CI)
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "src" / "orqestra"
CORE_MODULES = ["errors", "ids", "models", "blocks", "messages", "usage", "types", "events", "media", "protocols", "context", "settings", "hooks", "serialization", "jsonschema"]
PACKAGE_MODULES = {
    "tools": ["schema", "decorator", "context", "registry", "guards", "executor", "loop"],
    "llm": ["capabilities", "pricing", "retry", "routing", "model", "client", "streaming", "registry", "providers", "structured", "listing", "media"],
}
START, END = "# sync-exports:start", "# sync-exports:end"


def core_names() -> list[str]:
    names: set[str] = set()

    for module in CORE_MODULES:
        names.update(importlib.import_module(f"orqestra.core.{module}").__all__)

    return sorted(names)


def package_names() -> list[str]:
    """Public names of the layers above ``core`` (re-exported at the top level)."""
    names: set[str] = set()

    for package, modules in PACKAGE_MODULES.items():
        for module in modules:
            names.update(importlib.import_module(f"orqestra.{package}.{module}").__all__)

    return sorted(names)


def block(names: list[str]) -> str:
    body = "".join(f'    "{name}",\n' for name in names)

    return f"{START}\n__all__ = [\n{body}]\n{END}"


def rewrite(path: Path, names: list[str]) -> str:
    text = path.read_text()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)

    return head + block(names) + tail


def main() -> int:
    core = core_names()
    top = sorted(set(core) | set(package_names()))
    changed = False

    for path, names in ((ROOT / "core" / "__init__.py", core), (ROOT / "__init__.py", top)):
        new = rewrite(path, names)

        if new != path.read_text():
            changed = True

            if "--check" not in sys.argv:
                path.write_text(new)

            print(f"{'out of date' if '--check' in sys.argv else 'updated'}: {path.relative_to(ROOT.parent.parent)}")

    return 1 if changed and "--check" in sys.argv else 0


if __name__ == "__main__":
    raise SystemExit(main())
