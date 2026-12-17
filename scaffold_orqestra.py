#!/usr/bin/env python3
"""
Scaffold the Orqestra SDK layout inside the CURRENT directory.

Run it from inside your existing `orqestra-sdk/` folder:

    python scaffold_orqestra.py            # create everything
    python scaffold_orqestra.py --dry-run  # just print what would be created

Safe to re-run: existing files are never overwritten, and nothing is deleted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

PKG = "src/orqestra"

# --------------------------------------------------------------------------- #
# Starter content for the files that need it. Everything else is created empty.
# --------------------------------------------------------------------------- #

PYPROJECT = '''\
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "orqestra"
version = "0.0.1"
description = "Provider-agnostic AI SDK: LLMs, tools, agents, flows, RAG, MCP and local observability."
readme = "README.md"
requires-python = ">=3.11"
license = { text = "Apache-2.0" }
dependencies = [
    "httpx>=0.27",
    "pydantic>=2.6",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
cli = ["typer>=0.12", "rich>=13", "questionary>=2"]
ui = ["fastapi", "uvicorn"]
rag = ["sqlite-vec"]
mcp = ["mcp"]
all = ["orqestra[cli,ui,rag,mcp]"]

# `uv sync` installs this group by default
[dependency-groups]
dev = ["pytest>=8", "pytest-asyncio", "respx", "ruff", "mypy", "ipykernel"]

# The `orqestra` command is added back when cli/main.py exists:
# [project.scripts]
# orqestra = "orqestra.cli.main:main"

[tool.hatch.build.targets.wheel]
packages = ["src/orqestra"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
'''

README = "# Orqestra SDK\n\nProvider-agnostic AI SDK. Work in progress.\n"

GITIGNORE = """\
__pycache__/
*.pyc
.venv/
.env
.orqestra/
dist/
build/
*.egg-info/
.pytest_cache/
.mypy_cache/
.ruff_cache/
*.db
*.db-wal
*.db-shm
ui-web/node_modules/
"""

ARCHITECTURE = """\
# Orqestra architecture decisions

Paste this file at the start of any new AI-assistant session to restore context.

## Rules
1. Dependencies flow one way: core <- llm <- tools <- agents/flows <- config/cli/ui/integrations.
   Nothing lower imports anything higher. `observability` exposes a tiny interface everyone may import.
2. Messages are blocks (text, image, tool call, tool result, thinking) plus an opaque
   `provider_metadata` that round-trips untouched.
3. Normalized errors: every provider maps to our own exceptions. No string matching.
4. Every response carries usage and cost.
5. Sync and async from the start: chat/achat, run/arun, one shared implementation.
6. Providers are self-contained folders. OpenAI-compatible ones subclass the shared base.
7. Capabilities live in each provider's models.json. Unsupported features raise a clear error.
8. Retry, fallback and routing are separate mechanisms. Router implements the Provider protocol.
9. Tracing from day one via lifecycle events. Agents/flows emit events, never import the tracer.
10. Side effects are safe by default: no auto-retry, idempotency keys, guards in code, redaction.
11. YAML and Python are two views of the same Pydantic models. Secrets are env references only.
12. Tests ship with every feature: FakeProvider for failures, conformance suite per provider.
13. Lean base install (httpx, pydantic, pyyaml). Everything heavy is an extra, imported lazily.
14. Ship narrow, widen later. Milestone 1: chat, streaming, tools, errors on OpenAI + Anthropic.

## CLI vocabulary
- init, run, runs (list/view/replay/resume/retry/costs), approvals, ui, doctor, config, login, deploy
- replay = re-execute for debugging (recorded tool outputs by default)
- resume = continue a paused/crashed run from the journal
- retry  = start again as a new run

## Conventions
- Manifest: `orqestra.yaml`. Entry point: module-level `agent` (or `flow`), overridable via `entrypoint:`.
- `.env` = secrets (gitignored). `.orqestra/config.json` = non-secret settings. `.orqestra/local.db` = traces + journal.
- Model strings use `provider:model`.
"""

MODELS_JSON = '{\n  "provider": "",\n  "models": {}\n}\n'

INIT_PY = '"""Orqestra: provider-agnostic AI SDK."""\n\n__version__ = "0.0.1"\n'

CLI_MAIN = '''\
def main() -> None:
    print("orqestra CLI: not implemented yet")


if __name__ == "__main__":
    main()
'''

TPL_AGENT = '''\
"""Entry point for `orqestra run agent.py`. The CLI looks for a module-level `agent`."""
import orqestra as oq

agent = oq.Agent(
    model="openai:gpt-4o",
    instructions="You are a helpful assistant.",
    tools=[],
)
'''

TPL_MANIFEST = '''\
# orqestra.yaml: project manifest
name: my-agent
entrypoint: agent:agent        # module:variable

llm:
  model: openai:gpt-4o
  api_key: ${OPENAI_API_KEY}   # always an env reference, never a plaintext key

tracing:
  mode: offline                # offline | connected
  database: .orqestra/local.db

# deploy:                      # used by `orqestra deploy` (later)
#   region: af-south-1
'''

TPL_ENV_EXAMPLE = '''\
# Copy to .env and fill in. Never commit .env.
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
'''

TPL_GITIGNORE = '''\
.env
.orqestra/
__pycache__/
.venv/
'''

EXAMPLE_SINGLE = '''\
llm:
  model: openai:gpt-4o
  temperature: 0.2
  max_tokens: 1000
  api_key: ${OPENAI_API_KEY}
  timeout: 30
  retries: 2
'''

EXAMPLE_ROUTING = '''\
llm:
  temperature: 0.2
  max_tokens: 1000
  timeout: 30
  models:
    - { id: cheap, model: "deepseek:deepseek-chat", api_key: "${DEEPSEEK_API_KEY}" }
    - { id: strong, model: "openai:gpt-4o", api_key: "${OPENAI_API_KEY}" }
    - { id: backup, model: "anthropic:claude-sonnet-4-5", api_key: "${ANTHROPIC_API_KEY}" }
  routing:  { strategy: cost, max_cost_per_request: 0.05 }
  retry:    { max_attempts: 3, backoff: exponential, respect_retry_after: true }
  fallback: { enabled: true, order: cost, cooldown: 60 }
'''

UI_WEB_README = (
    "# ui-web\n\nFrontend source for the local dashboard and playground.\n"
    "Build output is copied into `src/orqestra/ui/static/` so pip users never need Node.\n"
)

CONTENT: dict[str, str] = {
    "pyproject.toml": PYPROJECT,
    "README.md": README,
    ".gitignore": GITIGNORE,
    "ARCHITECTURE.md": ARCHITECTURE,
    "ui-web/README.md": UI_WEB_README,
    f"{PKG}/__init__.py": INIT_PY,
    f"{PKG}/cli/main.py": CLI_MAIN,
    f"{PKG}/cli/templates/basic/agent.py": TPL_AGENT,
    f"{PKG}/cli/templates/basic/orqestra.yaml": TPL_MANIFEST,
    f"{PKG}/cli/templates/basic/env.example.tmpl": TPL_ENV_EXAMPLE,
    f"{PKG}/cli/templates/basic/gitignore.tmpl": TPL_GITIGNORE,
    f"{PKG}/config/examples/single_model.yaml": EXAMPLE_SINGLE,
    f"{PKG}/config/examples/routing_fallback.yaml": EXAMPLE_ROUTING,
}

# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #

ROOT_FILES = [
    "pyproject.toml", "README.md", "LICENSE", "CHANGELOG.md",
    "ARCHITECTURE.md", ".gitignore",
]

# Explicit files inside src/orqestra (relative to PKG)
PKG_FILES = [
    "py.typed",
    # core
    "core/models.py", "core/messages.py", "core/blocks.py", "core/types.py", "core/usage.py",
    "core/events.py", "core/errors.py", "core/protocols.py", "core/context.py",
    "core/ids.py", "core/serialization.py", "core/hooks.py", "core/settings.py",
    # llm
    "llm/client.py", "llm/registry.py", "llm/streaming.py", "llm/structured.py",
    "llm/retry.py", "llm/capabilities.py", "llm/pricing.py",
    # llm/routing
    "llm/routing/router.py", "llm/routing/strategies.py", "llm/routing/fallback.py",
    "llm/routing/health.py", "llm/routing/estimate.py",
    # llm/providers/_base
    "llm/providers/_base/openai_style.py", "llm/providers/_base/http.py",
    # tools
    "tools/decorator.py", "tools/schema.py", "tools/context.py",
    "tools/guards.py", "tools/executor.py", "tools/registry.py",
    # agents
    "agents/agent.py", "agents/loop.py", "agents/result.py", "agents/session.py",
    # runtime
    "runtime/journal.py", "runtime/store.py", "runtime/approvals.py",
    "runtime/resume.py", "runtime/approvers.py",
    # observability
    "observability/tracer.py", "observability/spans.py",
    "observability/redaction.py", "observability/queue.py",
    "observability/exporters/base.py", "observability/exporters/console.py",
    "observability/exporters/sqlite.py", "observability/exporters/otlp.py",
    "observability/exporters/cloud.py",
    # config
    "config/loader.py", "config/schema.py", "config/compiler.py",
    "config/expressions.py",
    "config/examples/single_model.yaml", "config/examples/routing_fallback.yaml",
    # flows
    "flows/flow.py", "flows/steps.py", "flows/dag.py",
    "flows/compensation.py", "flows/context.py",
    # mcp
    "mcp/client.py", "mcp/servers.py",
    # memory (placeholder: revisit when building agents; see memory redesign notes)
    "memory/base.py", "memory/buffer.py", "memory/summary.py", "memory/store.py",
    # rag
    "rag/pipeline.py", "rag/agentic.py",
    # cli
    "cli/main.py", "cli/project.py", "cli/discovery.py",
    "cli/output.py", "cli/prompts.py",
    "cli/tui/chat.py",
    "cli/commands/init.py", "cli/commands/run.py", "cli/commands/runs.py",
    "cli/commands/approvals.py", "cli/commands/ui.py", "cli/commands/doctor.py",
    "cli/commands/config.py", "cli/commands/login.py", "cli/commands/deploy.py",
    # cli/templates (package data, NOT python packages)
    "cli/templates/basic/agent.py",
    "cli/templates/basic/orqestra.yaml",
    "cli/templates/basic/env.example.tmpl",
    "cli/templates/basic/gitignore.tmpl",
    "cli/templates/basic/tools/__init__.py",
    "cli/templates/rag/.gitkeep",          # [later]
    "cli/templates/support-bot/.gitkeep",  # [later] WhatsApp / customer-support starter
    # ui
    "ui/server.py", "ui/auth.py",
    "ui/api/runs.py", "ui/api/stats.py", "ui/api/playground.py",
    "ui/api/approvals.py", "ui/api/project.py", "ui/api/models.py",
    "ui/playground/runner.py", "ui/playground/sessions.py",
    "ui/static/.gitkeep",
    # integrations
    "integrations/paystack.py", "integrations/flutterwave.py",
    "integrations/gig_logistics.py", "integrations/termii.py",
    "integrations/whatsapp.py", "integrations/mobile_money.py",
]

# Folders that only need to exist (python packages get an __init__.py automatically)
PKG_DIRS = [
    "rag/ingestion", "rag/embeddings", "rag/vectorstores", "rag/retrieval",
    "gateway", "cloud", "guardrails", "evaluation", "utils",
]

# Folders (relative to PKG) that are NOT python packages: no __init__.py
NON_PACKAGE_PREFIXES = ("ui/static", "config/examples", "cli/templates")

# One folder per LLM provider
SAME_FOUR = ["__init__.py", "provider.py", "config.py", "models.json"]
NATIVE = SAME_FOUR + ["translate.py", "streaming.py"]

PROVIDERS: dict[str, list[str]] = {
    "openai": SAME_FOUR,
    "anthropic": NATIVE,
    "gemini": NATIVE,
    "azure_openai": SAME_FOUR,
    "huggingface": SAME_FOUR,
    "deepseek": SAME_FOUR,
    "groq": SAME_FOUR,
    "mistral": SAME_FOUR,
    "together": SAME_FOUR,
    "fireworks": SAME_FOUR,
    "openrouter": SAME_FOUR,
    "ollama": SAME_FOUR,
    "xai": SAME_FOUR,
}

# Outside the package
OTHER_FILES = [
    # tests
    "tests/unit/llm/routing/test_router.py",
    "tests/unit/llm/routing/test_strategies.py",
    "tests/unit/llm/routing/test_fallback.py",
    "tests/unit/llm/routing/test_health.py",
    "tests/unit/cli/test_discovery.py",
    "tests/unit/cli/test_init.py",
    "tests/fakes/__init__.py",
    "tests/fakes/fake_provider.py",
    "tests/conformance/__init__.py",
    "tests/conformance/scenarios.py",
    "tests/conformance/test_providers.py",
    "tests/cassettes/.gitkeep",
    "tests/integration/.gitkeep",
    # frontend source (built output is copied into src/orqestra/ui/static/)
    "ui-web/README.md",
    # examples
    "examples/01_basic_chat.py",
    "examples/02_streaming.py",
    "examples/03_tools.py",
    "examples/04_agent.py",
    "examples/05_rag.py",
    "examples/06_flow_with_approval.py",
    "examples/07_mcp.py",
    "examples/08_llm_from_yaml.py",
    "examples/09_routing_and_fallback.py",
    # docs
    "docs/quickstart.md",
    "docs/providers.md",
    "docs/concepts/.gitkeep",
    "docs/guides/yaml_config.md",
    "docs/guides/cli.md",
    # scripts
    "scripts/.gitkeep",
]


def build_file_list() -> tuple[set[str], set[str]]:
    """Return (files, dirs) as posix paths relative to the current directory."""
    files: set[str] = set(ROOT_FILES)
    files.update(f"{PKG}/{rel}" for rel in PKG_FILES)
    files.add(f"{PKG}/__init__.py")
    files.add(f"{PKG}/llm/providers/__init__.py")
    files.update(OTHER_FILES)

    for name, names in PROVIDERS.items():
        files.update(f"{PKG}/llm/providers/{name}/{fname}" for fname in names)

    dirs: set[str] = {f"{PKG}/{rel}" for rel in PKG_DIRS}

    # every ancestor directory of every file
    for f in list(files):
        parent = Path(f).parent
        while parent.as_posix() not in (".", ""):
            dirs.add(parent.as_posix())
            parent = parent.parent
    # a directory needs a .gitkeep only if nothing at all lives beneath it
    def has_content(d: str) -> bool:
        return any(f.startswith(d + "/") for f in files)

    for d in dirs:
        if d != PKG and not d.startswith(PKG + "/"):
            continue
        rel = d[len(PKG):].lstrip("/")
        is_non_package = any(rel == p or rel.startswith(p + "/") for p in NON_PACKAGE_PREFIXES)
        if is_non_package:
            if not has_content(d):
                files.add(f"{d}/.gitkeep")
        else:
            files.add(f"{d}/__init__.py")

    return files, dirs


def default_content(path: str) -> str:
    if path in CONTENT:
        return CONTENT[path]
    if path.endswith("models.json"):
        provider = Path(path).parent.name
        return MODELS_JSON.replace('"provider": ""', f'"provider": "{provider}"')
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaffold the Orqestra SDK layout.")
    parser.add_argument("--dry-run", action="store_true", help="print actions without writing")
    args = parser.parse_args()

    base = Path.cwd()
    files, dirs = build_file_list()

    created_dirs = created_files = skipped = 0

    for d in sorted(dirs):
        target = base / d
        if not target.exists():
            created_dirs += 1
            if not args.dry_run:
                target.mkdir(parents=True, exist_ok=True)

    for f in sorted(files):
        target = base / f
        if target.exists():
            skipped += 1
            continue
        created_files += 1
        if args.dry_run:
            print(f"would create  {f}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(default_content(f), encoding="utf-8")

    verb = "Would create" if args.dry_run else "Created"
    print(f"\n{verb}: {created_files} files, {created_dirs} new folders "
          f"({skipped} existing files left untouched)")
    print(f"Location: {base}")


if __name__ == "__main__":
    main()
