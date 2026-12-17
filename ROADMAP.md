# Orqestra Roadmap

Orqestra is a provider-agnostic AI SDK and platform: LLMs, tools, agents, flows, RAG, guardrails, tracing, and a cloud to build, evaluate, fine-tune, host and deploy AI applications.

**How to read this file**

- Stages run in order. A stage starts only when the previous stage's **exit gate** passes.
- `[x]` done, `[~]` built but needs live verification, `[ ]` not started.
- Lower layers never import higher ones: `core <- llm <- tools <- agents / flows / runtime <- sandbox, browser, rag, cloud, ui`.
- Every stage ships with unit tests, mocked-HTTP tests where a network is involved, and a short live script the owner runs with real keys.
- Every call is traceable: cost, model, the reason it was chosen, attempts, failures.

---

## Stage 0: Foundation (done)

- [x] `core`: typed models, messages and content blocks, events, errors, hooks, settings (YAML, env, code)
- [x] `llm`: client, streaming, structured output, retry, capability catalogs, pricing
- [x] `llm/routing`: strategies (priority, cost, ...), fallback, health and cooldown, cost estimate, routing decision on every response
- [x] `oq.Model`, `LLM(models=one_or_list)`, `Routing`, `Retry`, `Fallback`
- [x] Providers on the OpenAI-style base: OpenAI (Chat Completions), Together, DeepSeek, Groq, Mistral, Fireworks, xAI, Moonshot, Ollama, OpenRouter, Hugging Face
- [x] OpenAI model catalog (40 current models, non-chat guarded)
- [x] `tools`: `@tool`, schema from type hints and docstrings, toolbox, executor, guards, approvals, call limits
- [~] YAML config discovery (`llm.yml`): unit tested, live check pending (`oq.get_settings().source_files`)

---

## Stage 1: More providers (current)

Goal: every provider below works end to end (chat, streaming, tools, images where supported) with routing, retry, fallback and cost tracking.

### 1.1 Native adapters (own request and response translation)

- [~] **Anthropic** (Messages API): system prompt, content blocks, tool use and tool results, images and PDFs, streaming events, extended thinking, prompt caching and cache-write pricing
- [~] **Gemini** (generateContent): contents and parts, function calling, images and files, streaming, thinking budget, grounding with Google Search. Env var: `GEMINI_API_KEY`, falling back to `GOOGLE_API_KEY`
- [~] **OpenAI Responses API**: items, reasoning summaries, image input, hosted tools, streaming; sits next to the Chat Completions adapter

### 1.2 OpenAI-style providers

- [ ] **Qwen / DashScope** (new provider folder; international and China base URLs; Qwen-VL for vision)
- [ ] **Azure OpenAI** (deployments, `api_version`, key or Entra auth)
- [~] **OpenRouter**: verify live (model ids, provider routing options, usage and cost fields)
- [~] **Hugging Face**: verify live (Inference Providers router and dedicated endpoints)
- [~] **DeepSeek direct**: verify live (`DEEPSEEK_API_KEY`, reasoning content)
- [~] Together, Groq, Mistral, Fireworks, xAI, Moonshot, Ollama: one live smoke test each

### 1.3 Any OpenAI-compatible server

- [ ] **`openai_compatible`** generic provider: any `base_url` (vLLM, SGLang, TGI, llama.cpp server, LM Studio, LiteLLM-style gateways, a company's own endpoint). Model list from the server's `/v1/models` or from the YAML. Capabilities and prices declared by the user
- [ ] Optional auth styles: bearer, header, none
- [ ] Reused later as the `orqestra:` provider that points at Orqestra Cloud endpoints

### 1.4 Cross-provider work

- [ ] Tool-call translation settled in one internal form, tested in every adapter (including parallel calls and `tool_choice`)
- [ ] `llm/hosted/` markers for provider-hosted tools (web search, code execution, file search); adapters translate or refuse clearly
- [ ] **Constrained output**: use each provider's strict mode where it exists (JSON schema, regex, grammar, guided decoding on vLLM and similar servers); when a provider has none, validate and repair with a bounded retry; record which path was used and any repair in the trace; conformance test that a schema-typed call returns a valid object on every provider
- [ ] Reasoning control per provider (`reasoning="off" | "low" | ..."`), mapped to each provider's switch (for example Together `reasoning.enabled`)
- [ ] One conformance suite (`tests/conformance`) run against every provider's mocked transport: text, streaming, tools, images, errors, usage
- [ ] Error mapping to the shared error types (auth, rate limit, quota, context window, content policy, timeout, server)
- [ ] Catalogs (`models.json`) for each new provider, with verified prices and dates
- [ ] `docs/providers.md`: one table of providers, features and env vars

### 1.5 Smarter routing (cheap, fast, escalate)

Today only `priority` and `cost` exist, and fallback moves on failure, not on difficulty.

- [ ] `latency` strategy (`strategy="fast"`): per-model timing (time to first token, total) recorded in the health tracker; ties broken by cost
- [ ] **Escalation (cascade) policy**: cheap model first, a validator on the response (parse failure, low confidence field, a business rule), then the next tier; one escalation per call by default; the cost cap covers all tiers
- [ ] Difficulty routing: rule-based first (input length, tools needed, amount or keyword rules), a small classifier router later
- [ ] Full fallback chain with a last resort: frontier, mid-tier, local (Ollama), then a cached answer when every model is down
- [ ] `RoutingDecision` records the tier that answered, whether it escalated, why, and the cost of each tier, so the trace UI can show it
- [ ] Mock-transport tests: cheap passes; cheap fails then strong passes; both fail; cost cap across tiers
- [ ] Eval (Stage 7): escalation rate and savings against "always strong"

**Exit gate:** conformance suite green for every provider; the owner's live smoke script passes for each provider the owner has a key for; a routed call falls back across two different providers and records the decision.

---

## Stage 2: Tool calling

- [ ] `oq.run_tools(calls, tools, context=None)`: parallel execution, per-tool timeout, errors returned to the model, unknown-tool and bad-argument handling, `parallel=False` per tool
- [ ] Multi-step tool loop on `LLM` with `max_steps`, cost cap and loop detection
- [ ] Streaming tool calls
- [ ] `oq.hosted.*` tool markers declared in `tools=[...]` next to normal tools
- [ ] Result size limits and untrusted-content tagging for tool output
- [ ] Example app: research assistant (Tavily search and extract tools, Markdown system prompt, SQLite history)
- [ ] End-to-end YAML app: tool loop + routing + fallback tested on Together, OpenAI, Qwen, Ollama, DeepSeek, Anthropic, Gemini

**Exit gate:** the research assistant runs on at least three providers with one YAML file; a failing tool does not crash the turn; parallel calls verified.

---

## Stage 2.5: Standard toolkit (`oq.toolkit`) and hosted tools

Ready-made tools any agent can switch on, built with the same rules as user tools: typed arguments and results, timeouts, result size caps, `side_effects` and `needs_approval` set correctly, untrusted-content tagging for anything fetched from outside, cost recorded, mocked tests.

Two flavours, both supported: **generic tools** (same interface on every backend, swap providers without changing code) and **service bundles** (everything one provider offers). Full usage examples: `TOOLKIT_USAGE.md`.

- [ ] `oq.toolkit.web_search` (generic): one tool, pluggable backends (DuckDuckGo with no key, Tavily, Exa, Firecrawl, Brave, Serper or Google, SearXNG), chosen with `backend="..."`; typed `SearchHit` results (title, url, snippet, date, source); results usable as citations; used bare for defaults or called to configure (`web_search(backend="tavily", max_results=5)`)
- [ ] `oq.toolkit.read_page` (generic): fetch a URL, clean to Markdown, PDF support (`allow_pdf`), `max_chars`, size cap, protection against calls to internal addresses (SSRF), robots rules, content tagged as untrusted; optional `backend="firecrawl"` (or Tavily extract) as the fetch engine for JavaScript-heavy pages
- [ ] **Service bundles**, each exposing the whole service as separate tools sharing one key and one HTTP client:
  - `oq.toolkit.tavily()`: search, extract, crawl, map
  - `oq.toolkit.exa()`: search, contents, find_similar, answer
  - `oq.toolkit.firecrawl()`: scrape, crawl, map, search, extract
  - (capabilities checked against each service's current API when built; more bundles such as Brave, Serper or Jina Reader later)
- [ ] Bundle controls: `only=[...]` picks capabilities, `approve=[...]` requires a person's approval per capability (the request shows the real arguments), `prefix=False` drops the provider prefix; tool names carry the provider prefix by default (`tavily_search`) so two bundles never clash
- [ ] A bundle can be passed straight into `tools=[...]` next to generic tools and the user's own tools
- [ ] Credit-heavy capabilities (crawl, deep research) report their cost so it counts toward the run `Budget`
- [ ] A name clash between two tools, or a missing key, fails when the agent is built, naming the tools or the variable
- [ ] Bundle options also settable in `llm.yml` (`toolkit: tavily: {api_key, only, approve}`), with the same three ways of passing keys as the generic tools
- [ ] `oq.toolkit.wikipedia`: search and fetch a page, any language
- [ ] `oq.toolkit.arxiv`: search papers and fetch one paper's details; no API key; typed results (id, title, authors, year, abstract, url, pdf url); options `max_results`, `categories`, `sort_by` (relevance or date); the sync `arxiv` client runs off the event loop; respects arXiv's rate limit with a polite delay and a retry; a timeout or empty result is an error result the model can read, never a crash; results are marked untrusted; no side effects, so it belongs in `all_safe()`
- [ ] Academic sources group (after `arxiv`, same typed `Paper` result so an agent treats them alike): Semantic Scholar, PubMed, Crossref; a de-duplication helper that merges the same paper by DOI or title across sources; an optional paper-to-full-text step through `read_page` or the Stage 6 PDF ingest
- [ ] `oq.toolkit.run_python`: runs code only inside a `Sandbox` (Stage 8); with no sandbox configured it refuses, it never executes on the host
- [ ] `oq.toolkit.ask_user`: pauses the run and waits for a person's answer (built on interrupts, Stage 4)
- [ ] `oq.toolkit.finish`: ends a run with a typed result (`output_type`), for agents that must return a validated object
- [ ] `oq.toolkit.transcribe`: speech to text through a provider audio model, local Whisper as an optional extra
- [ ] Everyday tools: `current_time` (with timezone), safe `calculator` (no `eval`), `http_request` (host allow-list; approval for anything that is not a GET), `read_file` and `write_file` limited to a chosen folder, JSON and CSV query helpers
- [ ] Planning and files from Stage 3 (`write_todos`, virtual filesystem) exported under the same namespace
- [ ] **Hosted tools**: `oq.hosted.web_search()`, `code_execution()`, `file_search()` declared in `tools=[...]`; each adapter translates to the provider's own tool (OpenAI Responses, Anthropic server tools, Gemini Google Search grounding); where a provider has none, the call either fails with a clear error or falls back to the matching toolkit tool (`oq.hosted.web_search(fallback=oq.toolkit.web_search)`)
- [ ] Hosted tool charges (per search) and the sources they return are recorded in `usage` and as `Citation` blocks
- [ ] **Credentials for toolkit tools**: resolved in this order: argument, then the `llm.yml` settings, then the environment variable; held as secrets (never printed, logged or traced); a missing key fails when the agent is built, with a message naming the variable; per-user keys through a secrets resolver on the run context (shared with delegated auth, Stage 3)
- [ ] `oq.toolkit.all_safe()` returns the set that needs no approval and has no side effects
- [ ] Conformance test: the same question answered with a hosted tool and with the toolkit tool, on each provider that supports hosted search
- [ ] Agent result fields for tools and sources (names to confirm): `citations`, `output` (validated object from `finish`), `steps` (every tool call with arguments, result, duration, cost, attempts)
- [ ] Test helper: a fake search backend (`oq.toolkit.testing`) so agents using the toolkit are tested with no network and no key
- [ ] Mocked-transport tests for every backend and bundle (success, rate limit, bad key, timeout, oversized result); one live smoke script per service for the owner to run with real keys
- [ ] `docs/toolkit.md` built from `TOOLKIT_USAGE.md`, one working example per tool and per bundle
- [ ] **Core changes this stage needs** (all additive, new fields with defaults): charge tool spend to `Budget` (credits from a crawl or search count toward `max_cost_usd`); a secrets resolver on `RunContext`; cost and sources on tool results and tool events; a `toolkit:` section in the settings schema (plaintext keys in YAML stay refused; `${VAR}` references are the way, interpolation to confirm); one new error for duplicate tool names at build time (`MissingCredentialsError` is reused for missing keys); `oq.hosted.*` markers use the existing `ToolSpec` `builtin` type

**Exit gate:** a research agent answers a question with cited sources using `oq.toolkit.web_search` + `read_page` on three providers, and with `oq.hosted.web_search` on the providers that offer it; the same agent works with the Tavily, Exa and Firecrawl bundles; keys pass all three ways (argument, `llm.yml`, environment); an injected web page cannot trigger a tool call; a crawl's cost shows up in the run budget; `run_python` refuses without a sandbox.

---

## Hardening gate (before the Agent)

Written from a read-through of the retry, routing health, transport, events, hooks and executor code. Nothing here has been load tested. Full detail in `HARDENING.md`.

- [ ] **Shared-state interfaces** in `core/protocols.py`, with in-memory defaults: `HealthStore`, `BudgetStore`, `IdempotencyStore`, `Checkpointer`, `Session` (conversation history, with a concurrency-safe write), `ConcurrencyLimiter` / `RateLimiter` for model calls
- [ ] Real **circuit breaker** (closed, open, half-open with limited probes) for models, tools and MCP servers, replacing the plain cooldown
- [ ] Explicit HTTP pool limits and per-provider timeouts
- [ ] `EventBus` backpressure (bounded queue, drop or block policy, counter); bounded or rotating `EventLog`
- [ ] **Resilience tests** on the mock transport: 429 storm with and without `Retry-After`; dropped connection mid-stream; slow and crashing event subscribers; dead model that recovers; side-effecting tool that times out (no retry); budget, deadline and cancellation mid-run; one small load test (500 concurrent calls, throughput and memory recorded)
- [ ] **Security audit**: no API key or `Authorization` header in any error, event, log or trace; `redact_keys` applied to every captured payload including tool arguments and results; secrets only from the environment; tenant and permission filters come from the run context, never from the model; SSRF protection and allow-lists for anything that fetches or calls out; redaction before anything leaves the process (trace exporters, session storage, logs)

**Exit gate:** the resilience tests pass; two workers share one dead-model verdict and one per-user budget; a duplicate request causes one side effect; two simultaneous requests on one session do not corrupt it; the audit is done.

---

## Stage 3: Agent

Build in slices, each shipped with its tests, in this order:

1. Core loop: instructions, tools, typed `output_type`, limits (`max_rounds`, `max_cost_usd`), hooks, events
2. Sessions and history policy
3. Handoffs and `as_tool()`
4. Agent-level guardrails (working once Stage 5.2 lands)
5. MCP servers (needs the MCP client from Stage 8, unless a minimal client is pulled forward; open decision)
6. Checkpointer and resume (working once Stage 4 lands)

Every argument exists in the signature from slice 1; an argument whose feature is not built yet raises a clear error.

- [ ] `oq.Agent` core loop: model call, tool calls, execute, append, repeat, on one shared `RunContext`; limits through `Budget` (`max_llm_calls` taken from `max_rounds`, and `max_cost_usd`); structured `output_type`
- [ ] **`Session` protocol** in `core/protocols.py` (`get(session_id, limit)`, `add(session_id, messages)`, `clear`): holds conversation history, one record per conversation; the full record is stored and nothing is trimmed in storage; session ids are namespaced per tenant
- [ ] Session backends under `oq.sessions.*`: memory, SQLite, Redis, Postgres, plus an encrypted wrapper; used as `Agent(session_store=...)` and `await agent(message, session="user-42")`; the `LLM` conversation helper uses the same store
- [ ] **History policy** (`oq.History`): token window, `keep_last`, summarise older turns, clear old tool results; runs as the `llm.before` hook and shapes only what the model sees; the trace records what was dropped or summarised
- [ ] After any trimming `validate_conversation` runs, so a tool call is never separated from its result and the history stays valid for every provider
- [ ] Summaries are stored as their own record; the original messages stay in an archive
- [ ] **Session production rules**: a version check or lock on write (two requests on one session cannot corrupt it); the write is part of the turn: retry on failure, alert if it still fails; idempotent saves (a retried request does not duplicate messages); retention (expiry time) and "delete this user's data"; optional redaction before storing; tenant isolation; a size limit per session
- [ ] Session tests: concurrent writes to one session; trimming never splits a tool call from its result; summary round trip; delete-user-data; backend failure in the middle of a write
- [ ] Lifecycle hooks (before and after tool, before and after model, on stop)
- [ ] Agents as tools, subagents with isolated context, handoff
- [ ] **`Agent` signature** (every argument optional except the model): identity (`name`, `description`); model (`llm`, `reasoning`, `tool_choice`); instructions (`instructions` as text, a function of the run context, or a prompt reference; aliases `system` and `prompt=`; exactly one may be given); capabilities (`tools`, `mcp_servers`, `handoffs`); typed contract (`input_type`, `output_type`, renamed from `input` and `output` to avoid confusion with guardrails); safety (`input_guardrails`, `output_guardrails`); memory and durability (`session_store`, `history`, `checkpointer`); limits (`max_rounds`, `max_cost_usd`); `hooks`
- [ ] **Reserved arguments fail loudly**: an argument whose feature is not built yet (for example `checkpointer=` before Stage 4) raises a clear "not implemented yet" error; nothing is accepted and silently ignored
- [ ] **`mcp_servers=[...]`**: MCP servers are tool sources connected at run time (`async with agent:` or `await agent.connect()`, connecting automatically on the first call); per-server `only`, `approve`, timeout and circuit breaker; tool names prefixed by server; a name clash with another tool is caught when the server connects; a server that dies mid-run becomes an error result, not a crash
- [ ] **Agent guardrail rules**: input guardrails run on the first agent of a chain, output guardrails on the last, and an agent in a handoff chain may set its own; input guardrails run alongside the model call where possible, output guardrails after the answer; a failed check raises `GuardrailTripped` carrying the guard and the reason; the run stops and the trace records it
- [ ] **Instructions as a function**: `instructions=lambda ctx: ...` builds text from the run context (date, user, tenant); `prompt=oq.prompt(name, label=..., variables=...)` loads a versioned prompt (Stage 5.3)
- [ ] **`agent.as_tool()`**: the caller keeps control; the sub-agent runs in an isolated context and its typed output comes back as the tool result
- [ ] **`ToolSource` protocol** in `core/protocols.py`: any object that can turn itself into tools (agent, retriever, RAG pipeline, service bundle); `tools=[...]` accepts tools and tool sources alike
- [ ] **Typed handoffs**: a handoff carries a Pydantic model (`Handoff[T]`), validated when Agent A passes it and again when Agent B receives it; a bad payload is an error with a clear message, not free text; the payload is recorded in the trace
- [ ] **Delegated auth**: tools receive a scoped credential through the run context (a token vault); the model never sees the raw token; tokens are redacted from every event and trace
- [ ] **Handoff details**: each target is shown to the model as a tool `handoff_to_<name>` built from the target's input type and carrying the target's `description`; `oq.handoff(agent, description=..., history="none" | "summary" | "full")` overrides per handoff (default: only the typed payload is passed, not the whole history); one shared run context (budget, deadline, cancellation); `HandoffStarted` and `HandoffCompleted` events with the payload; a checkpoint at every handoff
- [ ] **Return handoffs (hub and spoke)**: a specialist may hand back to the triage agent (triage to specialist to triage is a normal trip and is allowed); `handoffs` stays a plain list that can be appended to after creation (`faq.handoffs.append(triage)`), because two agents that point at each other cannot be built in one expression; an optional shorthand such as `return_to=triage` (name to confirm); `oq.handoff(triage, description="...")` says when to return; on the next user message of a session the run starts at a chosen agent: `resume_at="entry"` (default, the triage agent) or `"last"` (the agent that spoke last, as the OpenAI Agents SDK does)
- [ ] **Typed run state (`deps`)**: an optional, typed object of the application's own state (for example `AirlineState` with passenger name, confirmation number, seat) carried on the `RunContext` and shared by every agent and tool in the run, including across handoffs; `oq.Agent[AirlineState](...)` is generic over it and `await agent(message, deps=AirlineState())` passes it in; tools read and update it through their tool context; it is never sent to the model unless a tool or instruction puts a value in text; it is saved at every checkpoint and restored on resume; redacted in events and traces by default; separate from `RunContext.attributes` (labels stamped on events); optional with `None` as the default, so nothing existing changes
- [ ] **Caller identity (read-only)**: a frozen, validated object set by the application when the run starts (`user_id`, `tenant_id`, `roles`, `locale`, `plan`), carried on the `RunContext` as `ctx.caller` and never settable by the model or by a tool; separate from `deps` (state that changes during the run); it is what tenant filters, session namespacing, per-user budgets, per-user secrets lookup, approval rules and audit records read, so those no longer depend on each tool remembering to check; included in every event and trace (ids only, no personal data beyond what the application chooses); optional with `None` as the default
- [ ] **Traced, safe state changes**: every change to `deps` is recorded as a `StateUpdated` event (field, old value, new value, which tool or agent, redacted by default), so a run's state history can be read in the trace, diffed between checkpoints and replayed; `deps` must be a Pydantic model and assignments are validated, so a tool cannot store a wrongly typed value; tools that run in parallel in one step have their changes applied in call order after the step, and two tools writing the same field in one step is flagged in the trace; optional per-field merge rules (for example append to a list) may follow later (name to confirm)
- [ ] **Core changes for the two items above** (all additive): optional `caller` and `deps` parameters on `RunContext` (and passed to `child()`); a `StateUpdated` event in `core/events.py`; checkpoint serialization of `deps`; `LLM` and `ToolExecutor` keep working with neither set
- [ ] **Handoff guards**: `max_handoffs`; repeat limit (the same agent entered more than a set number of times in one request, default 3, stops A to B to A to B to A ping-pong without banning a normal return trip); a handoff to an agent not listed in `handoffs=[...]` is refused; an invalid payload goes back to the calling agent as an error to fix; build time: a warning for a handoff target without a description, an error for two targets with the same name
- [ ] **`AgentResult`** (what `agent.run(...)` returns): `text`, `output` (typed by the last agent that ran), `path` (names of the agents that ran, in order), `steps` (one entry per model call or tool call: name, arguments, result, duration, cost, attempts), `cost_usd` (models plus billed tools), `usage` (tokens including reasoning tokens), `routing`, `attempts`, `reasoning` (readable when the provider exposes it; token counts only when it hides it), `citations`, `trace_id`, `to_dict()` and `to_json()`; a compact `repr` (status, rounds, duration, cost, model, one line per step); agent config is named once and never repeated per item; the raw provider data stays under `provider_data` so nothing is lost; secrets are redacted
- [ ] **Tool guardrails**: `input_guardrails` and `output_guardrails` on a single tool (also applied to a whole `ToolSource` such as a bundle or MCP server); the input guard checks the arguments before the tool runs, the output guard checks the result before the model sees it; a guard can allow, block with a message the model can read and recover from, or redact; examples: refuse a refund above a limit, block a URL outside an allow-list, scan a fetched page for injected instructions, redact PII from a result; a blocked call is an error result, not a crash, and is recorded in the trace with the guard name and reason; guards run for MCP and hosted tools too; they are separate from approvals (approval asks a human, a guard decides by rule)
- [ ] **Additive-only rule for all of the above**: existing public behaviour does not change; every new argument and field is optional with the current behaviour as its default; `LLM`, `ToolExecutor`, `@oq.tool` and `ChatResponse` keep working as they do today; the existing test suite passes unchanged at every slice; a change that would break a current signature needs the owner's approval first
- [ ] **Interaction tests** for the combinations that can break: guardrails with handoffs, sessions with checkpoints, MCP with the build-time name check, the history policy with tool-call pairs, `as_tool()` inside a handoff chain, a reserved argument raising its error
- [ ] **`agent.graph()`** (static): the agent's possible paths from its definition (handoffs including return trips, `as_tool` sub-agents, tools, MCP servers as one node each) as JSON and Mermaid; used by docs, review and the UI's Definition view (Stage 4.2 holds the shared graph type)
- [ ] Skills: reusable instruction packs loaded on demand
- [ ] Streaming events for the whole run
- [ ] `Conversation` helper and `llm.chat(history, keep=True)`

### Deep-agent building blocks

- [ ] Planning tool (`write_todos`) and virtual filesystem tools, with state inside the checkpointed run state
- [ ] **Capability bundle**: tools + instructions + state fields + optional hooks, accepted by `Agent`
- [ ] `step.before` and `step.after` hook points (for example, stop after the same tool call repeats three times)
- [ ] Summarisation as a hook on `llm.before`
- [ ] Approval requests show the real tool arguments as readable text; approval rules inspect arguments, not only tool names (needed for gateways with one generic `call` tool)
- [ ] Tool spend counts toward `Budget`; stop a run when a prepaid balance is low
- [ ] `oq.agents.deep(...)` preset built from the pieces above

**Exit gate:** the support-triage project (orders, FAQ, approval-gated refund) runs on the Agent with tests for refusal, approval and cost cap; a deep-agent run (plan, files, sub-agent, approval) works end to end on a mock model; a triage agent hands a typed case to a specialist, the payload is validated and traced, a handoff loop is stopped, and the same specialist works as `agent.as_tool()`; a conversation continues after a process restart through a session, and the history policy never leaves a tool call without its result; every `Agent` argument whose feature is not built yet raises a clear error instead of being ignored.

### 3.5 Research agent (built right after the Agent)

A flagship agent built on the finished Agent, the toolkit and (as they land) RAG and tracing. It is also the first real test of the Agent, and it is entered in the Stage 9.5 comparison.

- [ ] `oq.agents.research(...)` preset (also usable as `agent.as_tool()`): plan the question, split into sub-questions, search and read pages through `oq.toolkit` (`web_search`, `read_page`, bundles, hosted search, and `arxiv` for papers), run sub-researchers in parallel with isolated context, merge, check, write a cited report
- [ ] Typed result: `ResearchReport` (answer, sections, `citations` with URL, quote and retrieval date, confidence, open questions); every claim traceable to a source it actually read
- [ ] Verification pass: a second step checks each claim against its cited page and flags unsupported ones; an unreadable or blocked source is reported, not hidden
- [ ] Source quality: de-duplicate, prefer primary sources, record the date; the user can add local documents (RAG) to the search once Stage 6 lands
- [ ] Limits: `max_cost_usd`, `max_rounds`, a time limit, and a max number of pages; a partial report is returned with the reason when a limit is hit
- [ ] Safety: fetched pages are tagged untrusted, SSRF protection on, tool guardrails scan pages for injected instructions
- [ ] Traced and costed per sub-question; resumable after a crash once the checkpointer lands
- [ ] Evals (Stage 7): a fixed question set with expected facts; citation accuracy, coverage, cost and time per question, on several models
- [ ] Practice project 7 (below); compared against LangGraph, OpenAI Agents SDK and the other frameworks on the same questions

**Exit gate:** the research agent answers a fixed question set with cited, verifiable claims on at least three providers; an injected page does not change its behaviour; a cost cap stops a runaway search with a partial report; the eval table shows citation accuracy, cost and time per model.

---

## Stage 4: Runtime and flows

### 4.1 Runtime (durability)

- [ ] Checkpointers (SQLite first, Postgres later); state saved after every step; built on the `EventStore` journal; holds run state (this run's messages, plan, files, pending approvals) and is separate from `Session`, which holds conversation history; a finished run's messages are written to the session
- [ ] Interrupts and resume for human approval, with edited state; an approval can wait days (stored request, no process kept alive) and the run resumes from the exact step
- [ ] Replay and fork from any step (time travel)
- [ ] Background and long-running runs; `waiting` status with the stored request
- [ ] Retry and cache policy per step; recursion limit
- [ ] Checkpointer and idempotency implementations on Postgres and Redis (the interfaces come from the hardening gate)
- [ ] Chat-history store whose write is part of the turn: retry on failure, alert if it still fails
- [ ] Replay with an injectable clock and recorded model and tool outputs, so a failed run replays exactly

### 4.2 Flows

- [ ] `flows/spec.py`: serializable graph (nodes, edges, config, positions), the single source of truth
- [ ] Typed shared state with reducers; conditional edges; cycles
- [ ] Parallel fan-out and fan-in; subgraphs
- [ ] Node types: trigger, agent, llm, tool, classify, switch, loop, human, reply, code
- [ ] Node registry with JSON Schema per node (the canvas builds forms from it)
- [ ] Python (`flow.add`, `>>`, `route.case`) and YAML forms of the same flow, with round-trip codegen; code that cannot be parsed back becomes one opaque `code` node
- [ ] Validation before run and before deploy
- [ ] Patterns: supervisor, handoff, swarm (`agents/patterns/`)
- [ ] Streaming modes: values, updates, tokens, custom events
- [ ] **`map` node (dynamic fan-out)**: run one branch per item of a list whose length is only known at run time (for example one researcher per sub-question), with a limit on branches, a limit on parallelism, and a merge step; each branch is its own instance in the trace
- [ ] **Agents inside flows, flows inside agents**: an `agent` node runs an `oq.Agent` and exposes its inner steps for drill-down; `flow.as_tool()` lets an agent call a whole flow (through the `ToolSource` protocol)
- [ ] **Graph events carry what a UI needs**: every node event has the flow and node id, the iteration number, the edge taken and the reason for a branch (the router's decision and its input); a loop records each pass as a separate node instance
- [ ] **Static graph export**: `flow.graph()` and `agent.graph()` return a serializable graph (JSON, plus Mermaid text for docs): for a flow, its nodes and edges; for an agent, its possible paths (agents reachable through `handoffs`, `as_tool` sub-agents, and tools, with MCP servers as one node each), so the possible paths can be seen before any run

**Exit gate:** a flow with a branch, a fan-out and a human approval pauses, survives a process restart, resumes, and replays from a chosen step.

**Exit gate (graphs):** a flow with a loop and a `map` node exports a graph; a run of it produces events from which the executed graph is rebuilt exactly (node, iteration, edge taken, branch reason); `agent.graph()` of the triage example lists every possible handoff path, including the return trip.

---

## Stage 5: Observe, guardrails, prompts

### 5.1 Tracing

- [ ] Span tree for every run (id, parent, kind, times, status, request, response, cost, tokens), built from lifecycle events
- [ ] **Spans carry graph information**: agent name, flow and node id, iteration number, the handoff target and payload, the router's decision, and parent links, so both the span tree and the graph views (Stage 9) can be rebuilt from stored events alone, with nothing guessed in the UI; the same fields are mapped into OTLP and LangSmith/Langfuse exports
- [ ] Exporters: console, SQLite (default), OTLP, cloud
- [ ] **Third-party observability, the user's choice**: Orqestra traces can go to LangSmith, Langfuse, Arize Phoenix, Datadog, Grafana or any OpenTelemetry backend instead of (or as well as) Orqestra's own store. Config only, no code change: `observe: {exporters: [langfuse, orqestra]}`
- [ ] OpenTelemetry exporter that maps spans to the OTel GenAI semantic conventions (model, tokens, cost, tool calls, finish reason, routing decision as attributes), so any OTLP-compatible platform can read them
- [ ] Native exporters for LangSmith and Langfuse where OTLP loses detail: feedback scores, prompt versions, dataset and experiment links, run tree shape
- [ ] Several exporters at once; each is isolated, so a slow or failing platform never slows or fails the run; redaction applies before anything leaves the process
- [ ] Optional import side: read traces from those platforms for evals (Stage 7)
- [ ] Docs page: "monitor Orqestra in LangSmith / Langfuse / Phoenix" with a working config for each
- [ ] Redaction and sampling; `@oq.trace`, `oq.observe.init(...)`, `oq.score(trace_id, ...)` for feedback
- [ ] Pluggable store interface (SQLite, Postgres, user-implemented)
- [ ] Exporters that batch and retry, so a slow database cannot stall a run
- [ ] Structured JSON logs with `request_id`, `user_id`, `thread_id`; no secrets or raw personal data

### 5.2 Guardrails

- [ ] `oq.Guardrails(input=[...], output=[...])` applied to every call of an `LLM`; the same guards work as `Agent(input_guardrails=[...], output_guardrails=[...])`, which start working here
- [ ] Guards: prompt injection (block), PII (redact), groundedness (flag), topic and policy
- [ ] Tool-output scanning for injected instructions
- [ ] Tool guardrails: the same guard types attach to a tool as `input_guardrails` (checks arguments before the call) and `output_guardrails` (checks the result before the model sees it); allow, block with a readable message, or redact; works for local, MCP and hosted tools; traced
- [ ] Permission modes (plan only, ask before edits, auto) on top of approvals
- [ ] Guards run alongside the model call where possible

### 5.3 Prompts

- [ ] Versioned prompts with labels (`production`, `staging`); change without redeploying code; used as `Agent(prompt=oq.prompt(name, label=..., variables=...))`

**Exit gate:** a traced agent run shows every model attempt, tool call, cost and guardrail decision; an injected web page is blocked in a test; the same run, exported to LangSmith and to Langfuse, shows the correct span tree, model, tokens, cost and tool calls (live check by the owner with real keys, plus mocked-exporter unit tests, including a failing platform that does not affect the run).

---

## Stage 6: Knowledge (RAG) and memory

Retrieval is built after Observe so retrieval quality can be traced and evaluated from the first version.

### 6.1 Ingestion

- [ ] Loaders: files (PDF, DOCX, HTML, Markdown, CSV), URLs, folders; connectors for Google Drive and Notion later
- [ ] Parsers with `parser="auto"`, including OCR for scans
- [ ] Chunkers: recursive, semantic, by heading, by page
- [ ] **Two-path PDF ingest**: fast path (PyMuPDF4LLM) for text PDFs; layout path (Docling, Marker, MinerU or PaddleOCR-VL) for scans, tables, formulas and multi-column pages; the parser is chosen per page
- [ ] **`Element` schema** for multimodal content: type (text, table, figure, image, formula), page, bbox, content, `search_text`, summary, meta. Tables as Markdown or HTML, figures captioned by a vision model, the original crop kept for the answer step
- [ ] Images posted by the user go through the same `Element` path

### 6.2 Embeddings

- [ ] `embed()` on the provider interface (OpenAI, Gemini, Qwen, Together, Hugging Face, Ollama, any OpenAI-compatible server)
- [ ] Local models (sentence-transformers) as an optional extra
- [ ] Batching, caching, cost tracking per embedding call

### 6.3 Vector stores

- [ ] Store interface; in-memory and SQLite (sqlite-vec) first
- [ ] Chroma, pgvector, Qdrant, Pinecone adapters
- [ ] Metadata filters, namespaces per tenant
- [ ] **Where the store lives**: the knowledge base owns it, chosen at creation: `oq.knowledge.create("name", store=oq.stores.qdrant(...), embedder=oq.embed("..."))`; `store=` accepts `memory`, `sqlite`, `pgvector`, `qdrant`, Chroma and Pinecone; also configurable in `llm.yml`; retrievers and pipelines built from a knowledge base never see which store it is
- [ ] Extend the existing `VectorStore` protocol (today: `ensure_collection`, `upsert`, `query`, `delete`; dense vectors only, exact-match filters): an optional hybrid or keyword query for stores that support it natively (Qdrant, Postgres full-text); for the others Orqestra keeps its own keyword index (SQLite FTS5) and fuses the two result lists with reciprocal rank fusion
- [ ] Richer metadata filters (ranges, sets) beyond equality, where the store allows
- [ ] `Embedder` protocol (none exists yet); one embedding model per knowledge base (a different one raises `DimensionMismatchError`; changing it means re-embedding)
- [ ] Tenant isolation: filter on `tenant_id` taken from the run context (default), or one collection per tenant (strict); never chosen by the model
- [ ] Multimodal: embed each element's `search_text` by default; an image-embedding model as an optional second vector

### 6.4 Retrieval

- [ ] Dense search, keyword (BM25), and hybrid search
- [ ] **Rerankers**: Cohere, Jina, Voyage, and a local cross-encoder; `rerank` as a model kind (already in the catalog kinds)
- [ ] Query rewriting, multi-query, citations with source spans
- [ ] Agentic RAG (the agent decides when and what to retrieve): route, rewrite, retrieve, grade, generate, verify
- [ ] Hybrid search as dense + BM25 + reciprocal rank fusion, then rerank
- [ ] Retriever tests on a labeled question set: recall@k, MRR, nDCG, compared across dense, BM25, hybrid and hybrid + rerank in one experiment table
- [ ] Citations with page and bbox, shown as a highlight in the UI; a verify step checks each claim against its cited chunk (hallucination check)
- [ ] RAG guardrails: injection inside retrieved documents, grounding check, tenant isolation
- [ ] `oq.knowledge.search("name", question)` and `oq.knowledge.create(...)`
- [ ] **`retriever.as_tool(name, description)`**: search as a tool the agent can call several times; typed `Hit` results (text, source, page, score, bbox, kind, citation_id); figure and table crops can be returned as images for vision models
- [ ] **`pipeline.as_tool(name, description)`**: a full RAG pipeline (hybrid or single search, reranker, query rewrite, answer, claim verification) as one tool returning a typed `RagAnswer` (text, citations, grounded, confidence); it says "unsure" when the documents do not
- [ ] Several knowledge bases as separate tools, each with its own description
- [ ] Rules: tenant and permission filters come from the run context, never from the model; retrieved text is marked untrusted; embedding, rerank and pipeline model calls count toward the `Budget`; each retrieval is one trace span with the scores before and after reranking and the chunks returned

### 6.5 Memory

- [ ] Buffer, summary and vector memory
- [ ] Long-term store shared across threads, per-tenant isolation; separate from `Session` (the session holds what was said, memory holds facts about a user), with the same retention and delete-user-data rules
- [ ] Context compaction policies

**Exit gate:** a knowledge base over a folder of PDFs answers with citations; retrieval is traced; hybrid plus rerank beats dense-only on a small test set; an agent uses `retriever.as_tool()` for multi-step questions and `pipeline.as_tool()` for simple ones; a prompt injected into a document cannot reach another tenant's data.

---

## Stage 7: Evals and datasets

- [ ] Datasets: upload, version, preview; build from production traces; labeling queue; feedback scores
- [ ] Synthetic data generation
- [ ] Scorers: code, LLM-as-judge, human; experiments that compare models, prompts and configs
- [ ] Online evals on live traces
- [ ] CI checks that block a bad release (`orq eval --fail-under`)
- [ ] RAG evals: retrieval hit rate, groundedness, answer relevance, citation correctness
- [ ] **Trajectory grader**: scores the path an agent took (which tools, in what order, how many steps, any forbidden call), not only the final answer; runs in CI and fails the PR on a wrong path
- [ ] Public benchmark report: the agent against a naive baseline on cost, speed and success, reproducible from one command
- [ ] Router eval: escalation rate, cost saved and quality lost against "always strong" (see 1.5)
- [ ] Experiments table: one row per example, one column per scorer, coloured score cells, two experiments side by side

**Exit gate:** one command compares two models on a dataset and reports quality, cost and latency; CI fails on regression.

---

## Stage 8: Sandbox, browser, computer use, MCP

- [ ] `Sandbox` interface with Docker, E2B and Daytona backends; per-user, resource limits, network policy, snapshots
- [ ] Coding toolkit inside the sandbox: bash, file read and write, edit, grep
- [ ] `browser/`: Playwright tools (navigate, read, click, type, screenshot) with approval before risky actions
- [ ] `computer/`: screenshot-based computer use
- [ ] MCP client (stdio, HTTP) and servers registry, used as `Agent(mcp_servers=[...])` (the argument is reserved from Stage 3); Orqestra agents and flows exposed as an MCP server
- [ ] MCP client requirements: streamable HTTP, custom headers (Bearer), OAuth later, pick a subset of a server's tools, per-server timeouts and circuit breaker, idempotency keys on side-effecting calls, tool spend into `Budget`
- [ ] **treg.to MCP** (`https://treg.to/mcp/`, about ten meta-tools, pay per call): config example, approval rules that inspect `call` arguments, `cost_usd` and `balance` handling, 402, 429 and 503 behaviour. Open decision: pull a minimal MCP client forward before this stage for the chief-of-staff project
- [ ] Agent-to-agent (A2A) interop
- [ ] Browser agent example: search flights, summarize, ask approval before booking

**Exit gate:** the browser agent completes one task in a container, every action is traced, and a risky action pauses for approval.

---

## Stage 9: CLI and local UI

- [ ] `orq` CLI: `init`, `run`, `runs`, `approvals`, `ui`, `doctor`, `config`, `login`, `deploy`
- [ ] Local UI server (FastAPI) with a static Next.js export
- [ ] Executions list and detail: Graph (DAG), Timeline, Tree, JSON, Definition tabs
- [ ] Node inspector with full request, response, cost and tokens
- [ ] Playground: compare models side by side, edit prompts, tools and schemas, replay any span, save as a prompt version or test case
- [ ] Approvals inbox
- [ ] **LangSmith-style trace page**: left span tree with duration, tokens and cost per span; right panels for Input, Output, Feedback and metadata; click a span for the full request and response
- [ ] **DAG view** as a separate tab: nodes are agents, model calls and tools; edges are control flow; shows which path actually ran and which did not, plus duration, cost, retries and fallbacks per node, and parallel branches. Reference designs to collect: the LangSmith graph and agentspan (screenshots still needed)
- [ ] **Two graph views over one component**: *Definition* (the possible paths, from the flow spec or `agent.graph()`) and *Execution* (what actually ran, rebuilt from spans), with the executed path highlighted on the definition and skipped branches greyed out
- [ ] **Loops and retries in the Execution view**: a node that ran several times shows "attempt 1, 2, 3" (collapsed, with an expand to see each pass), so a cycle in the definition is a readable sequence in the run; failed, retried and fallback calls are marked
- [ ] **Drill-down**: click an agent node to open its inner steps (model calls, tool calls, handoffs); click a `map` node to see its branches; click a handoff edge to see the typed payload
- [ ] The same graph component is used by the local UI and, later, the cloud UI and the canvas, so there is one implementation to test; it reads only the flow spec and the span schema
- [ ] Routing shown per call: which model answered, why it was chosen, whether it escalated
- [ ] Experiments table (from Stage 7) with coloured score cells

**Exit gate:** a run from the CLI appears in the local UI with a clickable DAG, and "open in playground" replays a model call.

**Exit gate (graphs):** the triage run (with a return trip) and a flow with a loop each show a Definition view and an Execution view; the path that ran is highlighted, a repeated node shows its attempts, and clicking an agent node opens its inner steps.

---

## Stage 9.5: Reference production system, deployment, and head-to-head comparison

Built after the stages above, to prove the SDK on real work before the cloud is built on top of it.

### 9.5.1 The production agents system

- [ ] A production-grade agents system built only on Orqestra: the support-triage system (handoffs, RAG tools, sessions, approvals) and the deep agent ("AI chief of staff" with MCP tools), sharing one deployment
- [ ] Everything in the Hardening gate passes against it, with the chaos tests run on the deployed system, not only on mocks
- [ ] Traces visible in Orqestra's own UI and in LangSmith and Langfuse (same run, same numbers)

### 9.5.2 Deployment

- [ ] Container image and compose file; configuration only from environment and `llm.yml`; secrets from a secrets store
- [ ] Health and readiness endpoints; graceful shutdown (finish or checkpoint in-flight runs); migrations for session, checkpoint and trace stores
- [ ] Redis and Postgres backends for shared state; several workers behind a queue; a load test with throughput, latency (p50, p95), cost and memory recorded
- [ ] Rollout and rollback steps; alerts on error rate, cost per run and budget exhaustion; a runbook for the failures the chaos tests cover
- [ ] Deployed to at least one real target (a single VM with Docker, and one managed platform)

### 9.5.3 Head-to-head comparison

The same tasks built with Orqestra, LangGraph, the OpenAI Agents SDK, and two more well-regarded frameworks (candidates: Pydantic AI and Google ADK; to confirm when we get here, since the field moves fast).

- [ ] Tasks: support triage with handoff and approval; a research task with web tools; a RAG question set with citations; a long-running task that must survive a process kill
- [ ] Fair rules: same models, same prompts, same tools, same budget, each framework at its pinned current version, every run repeated N times; failures published, not dropped
- [ ] Measured: success rate, cost, latency (p50, p95), tokens, lines of code, trace quality, and behaviour under the chaos suite (429 storm, tool timeout, process kill, duplicate request, two requests on one session)
- [ ] Resume correctness: kill the process mid-run and check each framework resumes without repeating a side effect
- [ ] One reproducible command and a public report, including where Orqestra loses

**Exit gate:** the reference system runs deployed, passes the chaos suite and the load test with recorded numbers, and the comparison report is published with raw data.

---

## Stage 10: Cloud and the visual builder

- [ ] `oq.Cloud()` client (reads `ORQESTRA_API_KEY`)
- [ ] Observe in the cloud: same span schema, multi-tenant, dashboards, alerts
- [ ] **Model Gateway**: one OpenAI-compatible endpoint for all providers, bring-your-own keys, fallback, retries, load balancing, semantic cache, rate limits, per-key budgets
- [ ] Deployments: `orq deploy`, environments, secrets, versions, canary and rollback, scheduled jobs, webhooks and queues for long runs
- [ ] Triggers (webhook, cron, WhatsApp) and connections (secrets stored per workspace, never in files)
- [ ] Platform: organizations, teams, roles, SSO, audit logs, scoped API keys, usage and billing, regions and data residency
- [ ] **Agent Builder**: drag-and-drop canvas over the flow spec, config panels generated from the node registry, "view as YAML or Python" toggle, run any node from the canvas, Monaco editor for code nodes
- [ ] The canvas reuses the Stage 9 graph component and shows a deployed run's Execution view on top of the flow it came from; an agent's `agent.graph()` can be imported as a starting canvas (read-only first); the cloud keeps the same span schema, so a graph looks the same locally and in the cloud
- [ ] Studio: notebooks and editor in the browser with secrets injected
- [ ] Integrations: Paystack, Flutterwave, Termii, GIG Logistics, WhatsApp, mobile money
- [ ] Redis and Postgres backends for `HealthStore`, `BudgetStore`, `IdempotencyStore` and the rate limiter, so many workers share one verdict and one budget

**Exit gate:** a flow built on the canvas deploys, serves traffic through the gateway, is traced, and can be edited as code and shown back on the canvas.

---

## Stage 11: Fine-tuning and model hosting

Fine-tuning needs three earlier stages: traces (Stage 5), datasets and evals (Stage 7), and the cloud (Stage 10). It comes after them on purpose.

### 11.1 Dataset builder

- [ ] Build training sets from documents and from production traces (filter, dedupe, PII redaction, format to SFT and preference pairs)
- [ ] Dataset versions linked to model versions

### 11.2 Fine-tuning jobs

- [ ] First through partners that already offer it: OpenAI, Together, Fireworks (`cloud.finetune.create(...)`, job status, live logs)
- [ ] Methods: SFT, LoRA and QLoRA, full fine-tune, DPO, GRPO-style reinforcement fine-tuning, distillation, embedding models
- [ ] Own GPU training on Orqestra Cloud after the partner path works
- [ ] Loss curves and checkpoints
- [ ] Automatic eval after training; deploy only if the eval gate passes

### 11.3 Hosting

- [ ] Serverless endpoints that scale to zero, dedicated GPU endpoints, autoscaling
- [ ] Many LoRA adapters on one base model, quantized variants, batch inference jobs
- [ ] Deploy any model from the registry or from Hugging Face
- [ ] The hosted model appears as `orqestra:<endpoint>` through the generic OpenAI-compatible provider from Stage 1, with a normal provider as fallback

### 11.4 Closed loop

- [ ] Traces feed datasets, datasets feed fine-tuning, the eval gate decides, canary rollout, instant rollback; triggers (manual, threshold, performance drop) and a per-tenant budget

**Exit gate:** documents become a dataset, a LoRA job runs, an eval compares it with the base model, the model deploys, and the `orqestra:` model serves traffic with a provider fallback.

---

## Stage 12: Later

- [ ] Voice and realtime agents (realtime models are already in the OpenAI catalog)
- [ ] Batch API, Files API and provider fine-tuning APIs surfaced uniformly
- [ ] Multi-region cloud, enterprise features, on-prem and edge deployment, low-bandwidth modes
- [ ] Local-language support (Yoruba, Hausa, Igbo, Swahili, Pidgin) across evals and fine-tuning presets

---

## Dependency map

```
Stage 1 providers
   -> Stage 2 tools
      -> Stage 3 agent
         -> Stage 4 runtime + flows
            -> Stage 5 observe, guardrails, prompts
               -> Stage 6 RAG + memory
               -> Stage 7 evals + datasets
                  -> Stage 8 sandbox, browser, MCP
                     -> Stage 9 CLI + local UI
                        -> Stage 9.5 reference system, deploy, comparison
                        -> Stage 10 cloud + visual builder
                           -> Stage 11 fine-tuning + hosting
```

## Product modules and where they land

| Module | Stage |
|---|---|
| Model Gateway | 10 (the generic `openai_compatible` provider that makes it consumable is Stage 1) |
| Playground | 9 (local), 10 (cloud) |
| Observe (tracing, dashboards, alerts, online evals, guardrails) | 5, then 7 and 10 |
| Prompts | 5 |
| Evals | 7 |
| Datasets | 7, extended in 11 |
| Knowledge Bases | 6 (SDK), 10 (managed) |
| Agent Builder | 3 (code), 4 (flows), 10 (canvas) |
| Deployments | 10 |
| Platform (orgs, roles, billing) | 10 |
| Studio | 10 |
| Finetune | 11 |
| Model Hosting | 11 |

## Practice projects (built on Orqestra)

The owner writes the code; they double as acceptance tests for the stage they need.

| # | Project | Needs | Notes |
|---|---|---|---|
| 1 | Support triage agent (Nigerian orders, refunds, tickets) | Stage 2 now; Stage 3 for the exit gate | In progress; data moves from in-memory to a database later |
| 2 | Receipt and invoice extractor | Stage 1 (structured output) | |
| 3 | Multilingual translation checker | Stage 1, Stage 7 | |
| 4 | Model benchmark harness | Stage 1.5, Stage 7 | Cost, latency and quality per model |
| 5 | **PDFtoChat**: multimodal agentic RAG with hybrid search, reranker, retriever and answer evals, guardrails, trace UI | Stage 6, 5, 7, 9 | Version A on LangChain and LangGraph first, version B on Orqestra |
| 6 | **Production deep agent** ("AI chief of staff"): planning, virtual filesystem, sub-agents, approvals, checkpointer, idempotency, circuit breaker, tracing, evals, cost tracking, tools through the treg.to MCP server | Hardening gate, Stage 3 (deep-agent blocks), 4, 5, 8 | Version A on `deepagents`, LangGraph and `langchain-mcp-adapters`; version B on Orqestra |
| 7 | **Research agent**: plan, parallel sub-researchers, cited report, claim verification, cost cap | Stage 2.5, Stage 3 (3.5), later 5, 6, 7 | Built right after the Agent; gets better as tracing, RAG and evals land |

---

## Working rules

- New code adds files and fields with defaults; it does not rename or remove what shipped.
- Run `scripts/sync_exports.py` and the full test suite after every delivery, and commit before applying the next one.
- Strict typing (pyright, `mypy --strict`) and ruff stay green.
- Provider facts (models, prices, parameters) are taken from current provider documentation and dated in the catalog.
