# Changelog

All notable changes to Orqestra. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the public API;
every such change is listed here.

## [Unreleased]

### Added
- Models: one client for OpenAI, Anthropic, Gemini, Together, Groq, DeepSeek, Mistral, Fireworks, xAI, Moonshot, Qwen,
  OpenRouter, Hugging Face, Ollama and any OpenAI-compatible server; streaming; typed output; images and files in
  messages; cost on every answer.
- Routing by priority or cost, retries, and fallback to another model, also for a stream until its first content.
- Budgets and deadlines for a run.
- Tools from Python functions, `run_tools`, and `ToolLoop` with step and cost limits and loop detection.
- Approvals before a tool runs, permission rules (`ReadOnly`, `CallLimit`, `ArgumentGuard` ...), guardrails, events.
- Payment safety: a side-effecting tool is never retried by itself, and a lost reply stops the run as "outcome unknown".
- Side-effecting tools are claimed in an `IdempotencyStore` before they run: a repeated call gets its first result back,
  and an action claimed by a crashed process is checked, never repeated. In memory, or `SQLiteIdempotencyStore` to
  survive restarts and share between workers.
- `@oq.tool(check=...)`: a function that finds out whether an uncertain action happened and returns
  `Outcome.done(result)`, `Outcome.not_done()` or `Outcome.unknown()`.
- `@oq.tool(idempotency_key=...)`: a business key (one refund per order) that holds across runs.
- `@oq.tool(undo=...)`, `ToolExecutor.undo(ctx)` and `ToolLoop(undo_on_failure=True)`: reverse a failed run's actions,
  newest first; a failed undo raises `CompensationError` naming what is left.
- Budgets reserve each model call's worst case before it is sent and settle it after, so calls running at the same
  time cannot overspend. A call without `max_tokens` is capped to what the budget can pay.
- `BudgetStore` and `SQLiteBudgetStore`: one budget shared by several processes; reservations left by a crashed worker
  expire.
- `SessionStore` (with a version check and `SessionConflictError`) and `Checkpointer` interfaces, with in-memory
  versions, for the coming Agent and durable runs.
- Events `ToolOutcomeChecked` and `ToolUndone`; `RunContext.side_effects`; the `oq.stores` module.
- A money-safety guide and a sixth example (a payment whose reply is lost, paid once).
- API keys are removed from provider error messages.
- A warning when a model used its whole token limit on thinking and returned no answer.
- HTTPS trusts the certificates the operating system trusts, so Orqestra works behind an antivirus or a company network
  that inspects HTTPS. Certificates are still checked.
- `oq.testing.FakeProvider` for tests without a network.
- Examples, a quickstart, a provider guide and a 24-lesson notebook.

### Changed
- A side-effecting tool that fails in a way that does not prove nothing happened (a dropped connection, a 5xx, a
  crash in its own code) now raises `ToolOutcomeUnknownError` after its `check`, instead of reporting a failure the
  model could answer by paying again. Raise a `ToolError` yourself to declare a failure as certain.
- A budget with a cost limit refuses a model whose price is unknown (it could not keep the limit). Give the model a
  price, or use `Budget(unpriced="allow")` (or `unpriced: allow` in `llm.yml`).
- `ToolLoop(max_cost_usd=...)` no longer lets the call that crosses the limit through: a call is sent only if its
  worst case fits. With `on_limit="return"`, a refused call ends the run with the partial result.
- A `ToolExecutor` keeps an in-memory idempotency store by default.
- The top level of `orqestra` holds the 45 everyday names. Everything else moved into modules: `oq.errors`,
  `oq.events`, `oq.messages`, `oq.testing` ... (see `docs/api.md`). The old names still work and warn with their new
  place until version 0.2.

### Fixed
- The `budget:` section of `llm.yml` was read but not applied; it now applies to every run a client starts by itself.
- Parallel tool calls could pass `max_tool_calls`; they are now counted atomically before they run.
- Input guardrails now run on plain `chat` and `stream` calls and on older messages; before, they ran only inside
  `ToolLoop`, so private data could reach the model. A redaction keeps the images and files of the message.
- Together's "model not available" answer moves on to the next model instead of stopping.
- Orqestra no longer fails to start on a computer without a home folder (some containers and cloud functions).
