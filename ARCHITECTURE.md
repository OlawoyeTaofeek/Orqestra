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
