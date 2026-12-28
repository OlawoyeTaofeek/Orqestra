"""Regenerate the public API files: ``__all__`` in ``orqestra/core``, the public modules, the moved-name table and ``docs/api.md``.

The public API has two levels:

* **everyday names** at the top (``oq.LLM``, ``oq.tool`` ...), written by hand in ``orqestra/__init__.py`` and kept small;
* **public modules** for everything else (``oq.errors``, ``oq.events`` ...), generated from ``PUBLIC`` below.

Type checkers cannot evaluate a computed ``__all__``, so the lists are written out literally. Run this after adding a
module or a public name::

    uv run python scripts/sync_exports.py          # rewrite
    uv run python scripts/sync_exports.py --check  # fail if out of date (CI)
"""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "src" / "orqestra"
CORE_MODULES = [
    "errors", "ids", "models", "blocks", "messages", "usage", "types", "events", "media", "protocols", "context", "settings",
    "hooks", "serialization", "jsonschema", "stores",
]  # fmt: skip
START, END = "# sync-exports:start", "# sync-exports:end"

# Public module -> (what it is for, the internal modules it exposes). Order matters: a name's home is the first module
# that has it. A source may be limited to some names: "core.context:FakeClock".
PUBLIC: dict[str, tuple[str, list[str]]] = {
    "errors": ("Every error Orqestra raises, and how provider failures are turned into them.", ["core.errors"]),
    "testing": ("Test without a network, a key or a bill.", ["llm.providers.fake:FakeProvider,Reply", "core.context:FakeClock"]),
    "messages": ("Messages and the parts inside them: text, images, files, tool calls.", ["core.messages", "core.blocks"]),
    "types": ("Requests, responses, usage and the options a call takes.", ["core.types", "core.usage", "core.models"]),
    "events": ("Everything that happens in a run, and the pieces of a stream.", ["core.events"]),
    "hooks": ("Code that runs around model and tool calls, including guardrails.", ["core.hooks"]),
    "context": ("The run a call belongs to: budget, deadline, cancellation.", ["core.context"]),
    "settings": ("Configuration from ``llm.yml``, the environment or code.", ["core.settings", "llm.model"]),
    "protocols": ("Interfaces to implement when you extend Orqestra.", ["core.protocols"]),
    "routing": ("Which model goes first, when to retry and when to fall back.", ["llm.routing", "llm.retry"]),
    "catalog": ("What each model can do and what it costs.", ["llm.capabilities", "llm.pricing", "llm.listing", "llm.price_sources", "llm.litellm_prices"]),
    "media": ("Embeddings, images, speech, transcription and video.", ["llm.media", "core.media"]),
    "providers": ("The adapters that talk to each AI company, and how to add one.", ["llm.providers", "llm.registry"]),
    "serialization": ("Saving and loading Orqestra objects, redaction and ids.", ["core.serialization", "core.ids"]),
    "stores": ("Where budgets, side-effect records, conversations and checkpoints are kept.", ["core.stores", "storage.sqlite", "storage.postgres", "storage.redis"]),
}
PACKAGES = {  # public as they are: their own __init__ lists the names
    "agents": "Agents, teams of agents (handoffs, agents as tools), sessions and history.",
    "chains": "Chains and prompt templates: a template, a model, a parser, a search or a function joined with >>.",
    "mcp": "Model Context Protocol: any MCP server's tools in an agent.",
    "tools": "Tools, the tool loop, permission rules and tool schemas.",
    "toolkit": "Ready-made tools: web search, pages, Wikipedia, arXiv, files, data, time, arithmetic, HTTP APIs, bundles.",
    "hosted": "Provider-hosted tools: web search, code execution and file search run by the model's own provider.",
    "llm": "The client and its stream objects.",
    "observability": "See what a run is doing: a live terminal view, and the exporter interface traces will use.",
}


def names_of(source: str) -> tuple[str, list[str]]:
    """``("orqestra.core.errors", [public names])`` for one source."""
    module, _, only = source.partition(":")
    path = f"orqestra.{module}"

    return path, only.split(",") if only else list(importlib.import_module(path).__all__)


def core_names() -> list[str]:
    names: set[str] = set()

    for module in CORE_MODULES:
        names.update(importlib.import_module(f"orqestra.core.{module}").__all__)

    return sorted(names)


def module_names() -> dict[str, dict[str, str]]:
    """Public module -> {name: internal module it comes from}."""
    found: dict[str, dict[str, str]] = {}

    for public, (_, sources) in PUBLIC.items():
        names: dict[str, str] = {}

        for source in sources:
            path, listed = names_of(source)

            for name in listed:
                names.setdefault(name, path)

        found[public] = names

    for package in PACKAGES:
        found[package] = dict.fromkeys(importlib.import_module(f"orqestra.{package}").__all__, f"orqestra.{package}")

    return found


def listing(names: list[str]) -> str:
    return "__all__ = [\n" + "".join(f'    "{name}",\n' for name in names) + "]\n"


def import_order(name: str) -> tuple[int, str]:
    """Ruff's order: CONSTANTS, then Classes, then functions."""
    return (0 if name.isupper() and len(name) > 1 else 1 if name[0].isupper() else 2, name)


def public_module(public: str, names: dict[str, str]) -> str:
    by_source: dict[str, list[str]] = {}

    for name, source in names.items():
        by_source.setdefault(source, []).append(name)

    imports = "".join(
        f"from {source} import (\n" + "".join(f"    {n},\n" for n in sorted(by_source[source], key=import_order)) + ")\n"
        for source in sorted(by_source)
    )

    tail = ERRORS_TAIL if public == "errors" else ""

    return (
        f'"""{PUBLIC[public][0]}\n\nGenerated by ``scripts/sync_exports.py``; edit that script, not this file.\n"""\n\n'
        f"{imports}\n{listing(sorted(names))}{tail}"
    )


# Old error names (removed before 1.0) fail with a message that names the one to use.
ERRORS_TAIL = '''

def __getattr__(name: str) -> object:
    from orqestra.core.errors import missing_error

    raise missing_error(__name__, name)
'''


def moved_table(top: list[str], modules: dict[str, dict[str, str]]) -> str:
    homes: dict[str, str] = {}

    for public, names in modules.items():
        for name in names:
            if name not in top:
                homes.setdefault(name, public)

    body = "".join(f'    "{name}": "{homes[name]}",\n' for name in sorted(homes))

    return (
        '"""Where names that used to sit at the top level live now.\n\n'
        'Generated by ``scripts/sync_exports.py``; edit that script, not this file.\n"""\n\n'
        f"MOVED: dict[str, str] = {{\n{body}}}\n"
    )


def summary(name: str, value: object) -> str:
    """The first sentence of a docstring, on one line; nothing for a value without its own."""
    text = inspect.getdoc(value) if inspect.isclass(value) or inspect.isroutine(value) else ""
    first = " ".join((text or "").split("\n\n")[0].split())

    if first.startswith(f"{name}("):
        return ""

    return first.split(". ")[0].rstrip(".").replace("``", "`").replace("|", "\\|")


def purpose(public: str) -> str:
    """What a public module is for, as Markdown."""
    return (PUBLIC[public][0] if public in PUBLIC else PACKAGES[public]).replace("``", "`")


def api_page(top: list[str], modules: dict[str, dict[str, str]]) -> str:
    package = importlib.import_module("orqestra")
    lines = [
        "# Public API",
        "",
        "<!-- Generated by scripts/sync_exports.py; do not edit by hand. -->",
        "",
        "Import Orqestra once and use two levels:",
        "",
        "```python",
        "import orqestra as oq",
        "",
        'oq.LLM("openai:gpt-4o-mini")      # everyday names are at the top',
        "oq.errors.RateLimitError           # everything else is in a module",
        "```",
        "",
        f"## Everyday names ({len(top)})",
        "",
        "| Name | What it is |",
        "|---|---|",
        *[f"| `oq.{name}` | {summary(name, getattr(package, name))} |" for name in top],
        "",
        "## Modules",
        "",
        "| Module | What it is for | Names |",
        "|---|---|---|",
        *[
            f"| [`oq.{public}`](#oq{public}) | {purpose(public)} | {len(names)} |"
            for public, names in modules.items()
        ],
        "",
    ]

    for public, names in modules.items():
        lines += [f"### `oq.{public}`", "", ", ".join(f"`{name}`" for name in sorted(names)), ""]

    return "\n".join(lines)


def core_init() -> str:
    text = (ROOT / "core" / "__init__.py").read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)

    return f"{head}{START}\n{listing(core_names())}{END}{tail}"


def main() -> int:
    top = list(importlib.import_module("orqestra").__all__)
    modules = module_names()
    files = {ROOT / "core" / "__init__.py": core_init(), ROOT / "_moved.py": moved_table(top, modules)}
    files |= {ROOT / f"{public}.py": public_module(public, modules[public]) for public in PUBLIC}
    files[REPO / "docs" / "api.md"] = api_page(top, modules)
    check, changed = "--check" in sys.argv, False

    for path, new in files.items():
        if not path.exists() or path.read_text(encoding="utf-8") != new:
            changed = True

            if not check:
                path.write_text(new, encoding="utf-8")

            print(f"{'out of date' if check else 'updated'}: {path.relative_to(REPO).as_posix()}")

    return 1 if changed and check else 0


if __name__ == "__main__":
    raise SystemExit(main())
