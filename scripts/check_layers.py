"""Check that Orqestra's packages only import from the layers below them.

    python scripts/check_layers.py          # exit 1 and list every wrong import

The rule (ARCHITECTURE.md): ``core`` imports nothing above it, ``llm`` imports only ``core``, ``tools`` only ``core``
and ``llm``, and so on up. A lower layer that needs something from a higher one defines a protocol in ``core`` and the
higher layer implements it. Every import counts, including ones inside functions, because a lazy import is still a
dependency.

Also refused:

* importing the user-facing facade (``import orqestra`` or ``from orqestra import x``) from inside a package: the
  facade imports everything, so it would hide an upward dependency;
* a package that is not listed in ``LAYERS``: a new package must be given its place before it is used.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "orqestra"

#: Each package and the packages it may import. Lower layers first.
LAYERS: dict[str, frozenset[str]] = {
    "core": frozenset(),
    "storage": frozenset({"core"}),
    "hosted": frozenset({"core"}),
    "llm": frozenset({"core"}),
    "tools": frozenset({"core", "llm"}),
    "mcp": frozenset({"core", "llm", "tools"}),
    "toolkit": frozenset({"core", "llm", "tools"}),
    "chains": frozenset({"core", "llm"}),
    "knowledge": frozenset({"core", "llm", "tools", "storage", "toolkit"}),
    "agents": frozenset({"core", "llm", "tools", "hosted", "storage"}),
    "observability": frozenset({"core", "llm"}),
    "ui": frozenset({"core", "observability"}),
    "cli": frozenset({"core", "observability", "ui"}),
}

#: Planned packages (designed, not built). Each raises FeatureNotBuiltError when imported, so nothing may import it.
PLANNED = frozenset({
    "browser", "cloud", "computer", "config", "connections", "evaluation", "finetuning", "flows", "gateway",
    "guardrails", "integrations", "memory", "prompts", "runtime", "sandbox", "triggers", "utils",
})


def _imports(tree: ast.AST) -> list[tuple[int, str]]:
    """``(line, dotted module)`` for every absolute import of ``orqestra`` in ``tree``."""
    found: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names if alias.name.split(".")[0] == "orqestra"]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "orqestra":  # from orqestra import x: x may be a package or a facade module
                found += [(node.lineno, f"orqestra.{alias.name}") for alias in node.names]
            elif node.module.startswith("orqestra."):
                found.append((node.lineno, node.module))

    return found


def check(root: Path = ROOT) -> list[str]:
    """Every wrong import under ``root``, as readable lines (empty when the layers hold)."""
    problems: list[str] = []
    packages = {path.name for path in root.iterdir() if path.is_dir() and not path.name.startswith("_")}

    for name in sorted(packages - set(LAYERS) - PLANNED):
        problems.append(f"src/orqestra/{name}/: a package with no layer. Add it to LAYERS in scripts/check_layers.py.")

    for file in sorted(root.rglob("*.py")):
        parts = file.relative_to(root).parts

        if len(parts) == 1 or "__pycache__" in parts:  # top-level facade modules may import anything
            continue

        if "templates" in parts:  # project templates are the user's code: they use the facade, as users do
            continue

        source = parts[0]
        allowed = LAYERS.get(source)

        if allowed is None:  # a planned package: checked by the "no layer" rule above
            continue

        shown = file.relative_to(root.parents[1]).as_posix()

        for line, module in _imports(ast.parse(file.read_text(encoding="utf-8"), filename=str(file))):
            target = module.split(".")[1] if "." in module else ""

            if target == source:
                continue

            if target == "" or target not in packages:
                problems.append(f"{shown}:{line}: imports the facade '{module}'; import from the package that defines it.")
            elif target in PLANNED:
                problems.append(f"{shown}:{line}: imports '{module}', which is planned and not built.")
            elif target not in allowed:
                problems.append(
                    f"{shown}:{line}: '{source}' may not import '{module}' "
                    f"('{source}' may use: {', '.join(sorted(allowed)) or 'nothing'})."
                )

    return problems


def main() -> int:
    problems = check()

    for problem in problems:
        print(problem)

    print(f"{len(problems)} wrong import(s)." if problems else "Layers hold.")

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
