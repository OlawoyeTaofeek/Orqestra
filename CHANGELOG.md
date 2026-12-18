# Changelog

All notable changes to Orqestra. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the public API;
every such change is listed here.

## [Unreleased]

### Added
- Stored traces: `oq.observability.trace(agent, sink)` turns events into spans (agent, model call, tool call) with
  exact nesting, and masks secrets by key name and by shape before storing. Sinks: `SQLiteTraceStore` (offline) and
  `OTLPExporter` (OTLP/HTTP JSON with OpenTelemetry GenAI and OpenInference attributes; presets `langsmith()`,
  `arize()`, `phoenix()`). With no sink, `settings.telemetry` decides. Export runs on a background thread, never
  blocks or breaks a run, and drops (and counts) spans when it falls behind.
- `orqestra traces list` and `orqestra traces show ID` (the `orqestra` command).
- Durable runs: `Agent(checkpointer=...)` saves the run after every tool round. An approval with no handler pauses the
  run (`result.paused`, `result.pending_approvals`); `agent.resume(run_id, {approval_id: decision})` continues it,
  in another process if needed. `agent.runs(status=...)` lists saved runs. `oq.stores.SQLiteCheckpointer`.
  `ApprovalDeferred`: an approval handler raises it to pause instead of answering.
- `oq.toolkit.run_python`: runs model-written Python in a Docker sandbox (no network, read-only filesystem, non-root,
  memory, CPU, process and time limits; input files in, created files out). `backend="subprocess"` only when asked
  for; `docker_available()`.
- MCP protocol 2026-07-28: `server/discover`, `_meta` on every request, the new HTTP headers, no session. The client
  tries it first and falls back to `initialize`; `oq.mcp.stdio(..., protocol="auto" | "modern" | "legacy")`;
  `MCPServer.protocol_version`.
- `run_python(files=folder)`: the folder is read again before every run, so files another tool saved earlier in the
  run are there. `TraceSummary.run_id` and `SQLiteTraceStore.traces(run_id=...)` (a resumed run has one trace per part).
- `apps/insight_desk`: a complete application on the SDK (three agents, real data, Docker sandbox, durable approval,
  traces, a Streamlit UI and a terminal runner), with offline tests.
- `web_search` backend `wikipedia` (any language); `auto` now prefers `SEARXNG_URL` to DuckDuckGo and falls back to
  Wikipedia when DuckDuckGo refuses.
- `oq.observability.ConsoleView`: a live terminal view of a run, drawn with `rich`. It shows:
  - each agent and which agent asked it;
  - each model call with its streamed text, time, tokens and cost ("cost unknown" for unpriced models);
  - hosted tool calls;
  - every tool call with its arguments and output;
  - answers passed back between agents;
  - retries, fallbacks, approvals, guardrails and budget warnings;
  - a per-agent table at the end.

  Use `with ConsoleView(llm): ...`. A drawing failure never breaks the run.
- `oq.observability.Exporter` and `watch(target, exporter)`: the seam the trace exporters use.
- `LLMTextDelta` (`llm.text.delta`): streamed model text on the event bus. It is opt-in:
  - it reaches only subscribers that name it exactly, never wildcard recorders;
  - it is emitted only while one is subscribed (`EventBus.asks_for`);
  - while one is, agents stream their model calls.
- `examples/10_research_desk.py` shows the run live (`--quiet` to hide, `--reasoning`, `--model`).
- `oq.toolkit`: `web_search` (backends `auto`, `tavily`, `duckduckgo`, or your own object; typed `SearchHit`),
  `read_page` (Markdown, public addresses only with every redirect checked, robots.txt, size caps, reading in parts),
  `wikipedia` (any language), `arxiv` (typed `Paper`), `current_time`, `calculator` (no `eval`),
  `http_request(allow=[...])` (approval for anything but GET), folder-confined `files` / `read_file` / `list_dir` /
  `glob` / `grep` / `write_file` / `edit_file`, `finish(output_type=...)`, and `all_safe()`.
- `oq.toolkit.testing`: `offline(handler)` answers every toolkit request without a network; `FakeSearch`, `search([...])`.
- Service bundles `oq.toolkit.tavily()` (search, extract, crawl, map), `exa()` (search, contents, answer) and
  `firecrawl()` (scrape, crawl, map, search, extract), with `only=`, `approve=` and `prefix=`; each call reserves its
  price and records what the service reports.
- `web_search` backends `exa`, `brave`, `firecrawl` and `searxng`; `auto` picks the first service with a key.
- `read_page(allow_pdf=..., backend="firecrawl" | "tavily")`.
- `oq.toolkit.json_query`, `csv_query`, `ask_user` (the terminal or your own channel) and `transcribe`.
- Keys from `llm.yml` (`toolkit:` section, `${VAR}` references only), and per-user keys:
  `api_key=oq.toolkit.PER_USER` with `oq.RunContext(secrets=...)` (`await ctx.secret(name)`).
- `oq.hosted.web_search()`, `code_execution()` and `file_search()`: the provider's own tools on OpenAI (Responses),
  Anthropic and Gemini, with a `fallback` tool elsewhere and `providers=` to choose; hosted searches are counted in
  `usage.provider_data["hosted_tool_calls"]` and added to the cost (`oq.llm.pricing.HOSTED_TOOL_PRICES`).
- `AgentResult.routing`, `attempts`, `reasoning` and `trace_id`; citations the provider gives in its answer (hosted
  search, grounding) are in `result.citations`.
- A run ended by `oq.toolkit.finish(output_type=...)` gives that type as `result.output`.
- An agent with two tools of one name fails when it is built, naming both.
- `oq.tools.Charge` and `oq.tools.run_of`; `paid()` charges the price a service reports.
- Example 10: a research desk (an editor and two specialists) that writes a cited report from live sources.
- `oq.tools.ToolOutput`: a tool result with `sources`, `untrusted` (wrapped in markers the content cannot close) and
  `cost_usd`; `oq.tools.paid(ctx, cost, label=...)` reserves a paid call's price on the run's budget before it is sent.
- `AgentResult.citations`: the sources of every tool, including those of agents used as tools; in `to_dict()`.
- `Budget.reserve_spend` and `RunContext.reserve_spend` / `record_spend`: money for things that are not model calls.
- `MCPTool.name` and `MCPTool.description`, like `@oq.tool` functions.
- A toolkit guide (`docs/guides/toolkit.md`).
- `oq.Agent`: instructions (text, or a function of the run), tools, typed `output_type` and `input_type`, limits
  (`max_rounds`, `max_cost_usd` for the whole run, `max_repeats`, run `timeout`), `on_limit`, `undo_on_failure`, and
  `run` / `arun` / `await agent(...)` / `invoke` / `stream` / `astream` / `batch` / `abatch`. Returns `AgentResult`
  with `output`, `steps`, `path`, `handoffs`, `usage` and `to_dict()`.
- `deps=` on a run: your application's objects, read by tools as `ctx.deps` and by instructions; never sent to the
  model. `RunContext(deps=...)` and `ToolContext.deps`.
- Typed deps: `Agent(deps_type=Shop)` types `deps=` on every run method and is checked when a run (or a handoff
  target, or an agent used as a tool) starts; tools declare `ctx: oq.ToolContext[Shop]`. `Agent` is now
  `Agent[OutputT, DepsT]` (the second parameter defaults to `Any`, so `Agent[Ticket]` still means the output type).
- `oq.History(summarize=True, summary_model=..., summary_words=...)`: turns that no longer fit become a running
  summary, stored in the session as its own record and extended later; its cost counts in the run.
- `oq.stores.PostgresSessionStore` (`pip install "orqestra[postgres]"`) and `oq.stores.RedisSessionStore`
  (`pip install "orqestra[redis]"`, with `ttl`), tested with the other stores by one contract suite against real
  servers (`tests/integration/test_session_stores.py`).
- `oq.tools.system_trust()`: pass as `verify=` to `httpx` in your own tools so HTTPS works behind an antivirus or a
  company network.
- Example 09: a travel-weather assistant on live data (Open-Meteo, Wikipedia) with typed deps, an agent as a tool, a
  typed answer and a follow-up on the same session.
- Sessions: `agent.run(..., session="id")` continues a conversation. `oq.stores.SQLiteSessionStore` keeps
  conversations across restarts and workers; runs on one session take turns, and a clash between processes adds the
  later turn after the earlier one, never interleaved. `oq.History(max_turns=, max_tokens=, clear_tool_results_after=)`
  shapes what the model sees and never separates a tool call from its result.
- Teams: `handoffs=[agent, oq.handoff(agent, input_type=..., history="none")]` (each a `transfer_to_<name>` tool, with
  typed and validated payloads, return trips, `max_handoffs` and `max_visits`), and `agent.as_tool()` (an isolated
  sub-agent that shares the caller's budget, deadline and `deps`; its cost counts in the caller's result).
- Agent `input_guardrails` (before any model call and before the session is stored) and `output_guardrails`.
- `oq.mcp`: an MCP client over stdio (`oq.mcp.stdio`) and Streamable HTTP (`oq.mcp.http`), with tool paging, change
  notices, `only` / `exclude` / `prefix` / `approve`, read-only hints mapped to side-effect rules, images in results,
  reconnecting after a drop, and a reduced environment for local servers (your keys are not passed on).
- `ToolSource` protocol: anything that supplies tools when a run starts (MCP servers today).
- `@oq.tool(ends_run=True)`: a successful call ends the run with its result (`stop_reason="tool"`).
- `ToolLoop(output_retries=1)` and `Agent(output_retries=1)`: a final answer that does not fit the requested type is
  shown back to the model with the problem and the schema, so it can answer again.
- `RunContext.child(timeout=...)`; event `HandoffOccurred`; errors `HandoffError` and `FeatureNotBuiltError`
  (`Agent(checkpointer=...)` raises it until Stage 4).
- An agents guide (`docs/guides/agents.md`) and examples 07 (a team with a session) and 08 (an MCP server's tools).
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
- A tool call that needs approval is checked against the tool's schema first: a call that could not run goes back to
  the model to fix, and nobody is asked to approve it. Arguments changed by the approver are checked the same way.
- Every tool call runs in its own child span, and an agent used as a tool reports `StepStarted` / `StepCompleted`
  (`step_type="agent"`), so traces nest exactly.
- `Agent(checkpointer=...)` is accepted (it raised `FeatureNotBuiltError` before); an object that is not a
  `Checkpointer` raises `ConfigurationError`.
- A typed answer that does not fit its type inside `ToolLoop` gets one more try by default (`output_retries=1`)
  instead of raising at once. `StructuredOutputError` now names the fields that failed and carries the `response`.
- The top level of `orqestra` adds `Agent`, `AgentResult`, `History` and `handoff` (49 names).
- A side-effecting tool that fails in a way that does not prove nothing happened (a dropped connection, a 5xx, a
  crash in its own code) now raises `ToolOutcomeUnknownError` after its `check`, instead of reporting a failure the
  model could answer by paying again. Raise a `ToolError` yourself to declare a failure as certain.
- A budget with a cost limit refuses a model whose price is unknown (it could not keep the limit). Give the model a
  price, or use `Budget(unpriced="allow")` (or `unpriced: allow` in `llm.yml`).
- `ToolLoop(max_cost_usd=...)` no longer lets the call that crosses the limit through: a call is sent only if its
  worst case fits. With `on_limit="return"`, a refused call ends the run with the partial result.
- A `ToolExecutor` keeps an in-memory idempotency store by default.
- The top level of `orqestra` holds the everyday names. Everything else moved into modules: `oq.errors`,
  `oq.events`, `oq.messages`, `oq.testing` ... (see `docs/api.md`). The old names still work and warn with their new
  place until version 0.2.

### Fixed
- Resuming a run where the approved call was an `ends_run` tool asked the model again; that call's result is now the
  answer.
- A tool call that hit the run's deadline could report a plain tool timeout instead of `AgentTimeoutError`.
- `arxiv` waits once when arXiv says it is busy (HTTP 429/503), instead of failing at once.
- The toolkit's HTTP `User-Agent` named the project's repository and its owner's account; it is now a generic label
  that identifies nobody.
- Anthropic refused a conversation that had used tools when the next request offered none (a handoff to an agent
  without tools). The earlier calls and results are now sent as text in that case.
- The editor (Pylance) reported `llm.refresh_prices()` as awaiting a non-awaitable; the variable is now typed.
- The `budget:` section of `llm.yml` was read but not applied; it now applies to every run a client starts by itself.
- Parallel tool calls could pass `max_tool_calls`; they are now counted atomically before they run.
- Input guardrails now run on plain `chat` and `stream` calls and on older messages; before, they ran only inside
  `ToolLoop`, so private data could reach the model. A redaction keeps the images and files of the message.
- Together's "model not available" answer moves on to the next model instead of stopping.
- Orqestra no longer fails to start on a computer without a home folder (some containers and cloud functions).
