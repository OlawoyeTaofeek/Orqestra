# Orqestra Hardening Backlog

**Document set**: `ROADMAP.md` (what and when) · `TOOLKIT_USAGE.md` · `HARNESS_USAGE.md` · `TRACING_USAGE.md` (use) · `TRACING_REFERENCE.md` (structures, arguments, store, wire format) · `CLOUD_ARCHITECTURE.md` · `FRAMEWORK_INTEGRATIONS.md` (other frameworks, later) · `HARDENING.md`. Where files disagree, `ROADMAP.md` wins and the other gets fixed. Africa adoption rules: `ROADMAP.md` section "Built for Africa, usable worldwide".

Written 2026-10-15 after a read-through of the retry, routing health, HTTP transport, events, hooks and tool executor code.
It is a backlog with the detail behind the roadmap's *Hardening gate* section. Nothing here is built.
Updated 2026-10-16 with sessions and history, handoffs, the toolkit, RAG tools, third-party tracing, deployment and the cross-framework comparison.
Updated 2026-10-21 with section H (the agent harness: files, context management, skills, memory, subagents, caching, profiles). Additions only.

**Verdict:** the design is sound and leaves room to scale. The current implementation is built for one process.
Nothing below needs a redesign. Most items are shared-state backends behind interfaces, and it is cheap to define
the interfaces early and painful to retrofit them later.

**Not measured:** this came from reading code. No load, soak or chaos test has been run.

---

## A. Shared state behind interfaces (define before the Agent)

Each is a protocol in `core/protocols.py` with an in-memory default and a Redis or Postgres implementation later.

- [ ] **HealthStore**: model health and cooldowns shared across workers (today: `HealthTracker`, per process)
- [x] **BudgetStore**: per-run, per-user and per-key spend enforced across workers. *Built 2026-12-18:* reserve-then-settle holds that expire, in memory and SQLite (`orqestra.stores`); Redis is Stage 10
- [x] **IdempotencyStore**: key to stored result, so a duplicate request returns the first result. *Built 2026-12-18:* claim, take-over by compare-and-set, complete, release; in memory and SQLite
  Keys come from `ids.idempotency_key`, or the tool's own `idempotency_key=` business key
- [~] **Checkpointer**: save run state after every step, keyed by `thread_id` (Stage 4); built on the `EventStore` journal. *2026-12-18:* protocol (`put`, `get`, `history`, `delete`) and an in-memory version; SQLite and Postgres come with Stage 4
- [~] **Session** (conversation history, kept separate from run state): `get`, `add`, `clear` by session id (*2026-12-18:* `SessionStore` protocol as `load`, `append` with a version check that raises `SessionConflictError`, `clear`; in-memory version); full record stored, trimming only shapes what the model sees;
  concurrency-safe write (version check or lock); idempotent saves; session ids namespaced per tenant (*2026-12-18, step 3:* SQLite, PostgreSQL and Redis versions, one contract suite against real servers; one run at a time per session in a process, and a clash between processes adds the later turn after the earlier one. Open: idempotent saves, tenant namespaces)
- [ ] **ApprovalStore** (pending requests and decisions, kept apart from the run state): `create`, `get`, `list_pending`, `decide` as compare-and-set, `expire_due`; exact arguments and their hash stored encrypted; there is no protocol yet (today the `ApprovalHandler` is an in-process `await`)
- [ ] **Secrets resolver** on the run context (per-user keys for tools, delegated auth); keys never reach the model or a trace
- [ ] **ConcurrencyLimiter / RateLimiter** for model calls (today only `ToolExecutor` limits parallelism)
- [ ] Real **circuit breaker** states: closed, open, half-open with a limited number of probe requests
  (today: a plain cooldown, after which every queued request returns at once). Apply to models, tools and MCP servers

**Exit test:** two worker processes share one dead-model verdict and one per-user budget; a duplicate request causes one side effect; two simultaneous requests on one session do not corrupt it.

## B. Load and backpressure

- [ ] Explicit HTTP pool limits and per-provider timeouts (today: httpx defaults, 60 s)
- [ ] `EventBus` backpressure: bounded queue for async subscribers, with a drop or block policy and a counter
- [ ] Bound or rotate `EventLog` (it keeps everything in a list)
- [ ] Trace exporters that batch and retry (Stage 5), so a slow database cannot stall a run
- [ ] Sync wrapper limits documented: one background thread; services should use the async API

**Exit test:** a slow subscriber does not grow memory without bound; 500 concurrent calls against a mock server finish
with a recorded throughput and memory figure.

## C. Durability (Stage 4)

- [ ] Checkpointer implementations: SQLite, then Postgres
- [ ] Interrupts (`waiting` status plus the stored pending request) and resume with edited state
- [ ] Approval lifecycle: run states (`waiting` with reasons), `ApprovalStore`, the five decisions (approve, modify, reject, reject and stop, edit state), expiry policy, who may approve, parallel approvals, reminders, version safety and audit trail (roadmap Stage 4.1)
- [ ] Replay and fork from any step; injectable clock and recorded model and tool outputs
- [ ] `Session` store whose write is part of the turn: retry on failure, alert if it still fails
- [ ] Retention (expiry time) and "delete this user's data" for sessions and long-term memory; optional redaction before anything is stored

**Exit test:** kill the process mid-run, restart, resume the same thread; replay a failed run exactly.

## D. Resilience tests (do these before Agent slice 1)

Using the existing mock transport:

- [ ] 429 storm with and without `Retry-After`
- [ ] Timeout and dropped connection in the middle of a stream
- [ ] A slow event subscriber and a crashing one
- [ ] A dead model that recovers (cooldown, then probe)
- [ ] A side-effecting tool that times out (unknown outcome, no retry)
- [ ] Budget exhausted mid-run; deadline reached mid-run; cancellation mid-tool
- [ ] Process kill with a checkpoint (after C)
- [ ] One small load test (see B)

Written when the feature they test lands (each is a test, not a promise that the feature exists today):

- [~] Two simultaneous writes to one session; trimming never separates a tool call from its result; a backend failure in the middle of a session write (*2026-12-18:* the first two are tested; the backend failure is open)
- [~] Return handoffs (*2026-12-18:* the first two are tested; the next message starts at the entry agent, `last` is open): triage to specialist to triage works; repeated ping-pong beyond the repeat limit is stopped; the next message in a session starts at the configured agent (`entry` or `last`)
- [ ] Caller identity: frozen after the run starts; a tool or the model cannot change it; the same value is visible to every agent in a handoff chain; tenant filters, session ids and per-user budgets take it from the context; a prompt claiming a role changes nothing
- [ ] State changes: each `deps` change produces a `StateUpdated` event; an invalid assignment is refused; parallel tools writing the same field in one step are applied in call order and flagged; a replay reproduces the same state history
- [ ] Run state (`deps`): shared by every agent and tool in a chain; never present in the model's messages; saved at each checkpoint and restored on resume; redacted in events and traces; two concurrent runs never share one object
- [ ] Handoffs: ping-pong is stopped; a handoff to an unlisted agent is refused; an invalid payload goes back to the calling agent; one budget covers the whole chain
- [ ] A web page or retrieved document containing instructions cannot trigger a tool call or reach another tenant's data
- [ ] `arxiv`: rate-limited or empty responses and timeouts become error results; a paper abstract containing instructions cannot trigger a tool call; the sync client never blocks the event loop; the same paper from two sources is de-duplicated
- [ ] `run_python` refuses without a sandbox; `read_page` refuses internal addresses; `http_request` refuses a host outside its allow-list
- [ ] A crawl or hosted search charges its cost to the run budget; a prepaid balance that runs low stops the run
- [ ] A slow or failing trace exporter (LangSmith, Langfuse, OTLP) does not slow or fail the run
- [ ] The minimal LangSmith exporter (Agent slice 1b) meets this test and the redaction rule from its first version, not only after Stage 5.1: a bad key, a timeout and a dropped connection leave the run unaffected, and no secret or unredacted content leaves the process
- [ ] MCP servers: slow, down, or changing its tool list mid-run; a name clash caught when the server connects; a dead server becomes an error result, not a crash
- [ ] A guardrail that fires in the middle of a handoff chain stops the run and is traced
- [ ] Interaction tests: guardrails with handoffs, sessions with checkpoints, MCP with name checks, the history policy with tool pairs, `as_tool()` inside a handoff chain
- [ ] A reserved `Agent` argument whose feature is not built raises its "not implemented yet" error
- [ ] Custom guardrails: a guardrail that raises, times out or returns a wrong type fails closed (block) unless `on_error="allow"` is set explicitly; a custom guardrail sees the same stage and content as a built-in one; a redacting guardrail on tool arguments blocks (arguments are never rewritten silently); an LLM-judge guardrail's cost is charged to the run budget and its span is in the trace; order and priority are deterministic; two guardrails that disagree resolve to the stricter verdict; the guardrail's own content (policy text, matched pattern) never leaks into the model's error message
- [ ] Block behaviour at tool stages: `on_block="error_result"` lets the model recover, `"stop_run"` raises `GuardrailViolationError`; both are traced with the guard name and reason; existing `add_guardrail` and `ToolGuard` defaults are unchanged
- [ ] Approvals that outlive the process: kill the process while a run waits, restart, decide three days later (fake clock), and the run resumes at the exact step with the tool running exactly once
- [ ] Approvals, decisions: two simultaneous decisions leave one winner and one clear conflict; an approval after expiry is refused; `modified` runs with the edited arguments; arguments that no longer match the stored hash are refused; a rejection with a reason lets the model adapt; reject-and-stop ends the run as cancelled; an unauthorised approver is refused and traced; a second identical click is ignored
- [ ] Approvals, running state: waiting time does not count against `timeout` but `max_wait` does; spent budget is kept; a side-effecting call in flight at the crash is marked outcome-unknown and not repeated; partial decisions in a parallel step survive a restart; cancelling a waiting run cancels its pending approvals; resuming with a changed agent definition is refused or migrated
- [ ] Approvals, data: the stored request holds no secret; events show redacted arguments while the encrypted store keeps the exact copy
- [ ] Graphs: the executed graph rebuilt from stored events equals what ran (node, iteration, edge, branch reason), including after a resume; a loop records one instance per pass; a `map` node over zero, one and many items; a `map` node over the branch limit is refused; `agent.graph()` lists every handoff path including return trips and flags an unreachable agent
- [ ] Tool guardrails: a blocked argument never reaches the tool; a blocked or redacted result never reaches the model; a block is an error result the model can recover from; the same guard works on local, MCP and hosted tools; a guard that crashes fails closed
- [ ] Compatibility: the existing test suite passes unchanged after every slice; a new argument left out behaves exactly as before; `ChatResponse`, `ToolExecutor` and `@oq.tool` signatures are unchanged

## E. Security audit

- [ ] Confirm no error message, event, log line or trace contains an `Authorization` header or API key
- [ ] Confirm `redact_keys` is applied to every captured payload, including tool arguments and results
- [ ] Untrusted-content tagging for tool output, fetched pages and retrieved documents (injection tests)
- [ ] Tenant and permission filters for retrieval and sessions come from the run context, never from the model
- [ ] SSRF protection for anything that fetches a URL; allow-lists for `http_request`; file tools confined to their folder
- [ ] Redaction runs before anything leaves the process: trace exporters (including third-party platforms), session storage, logs
- [ ] Guardrail plugins loaded by name (entry points or config) are an execution path for third-party code: loading is explicit (never automatic from the working directory), the plugin list is logged at start, and a guard cannot read secrets or the unredacted `deps` unless it is given them
- [ ] Approvals are decided only through the authenticated application path (API, CLI, inbox), never by text the model or a tool produces; the approver's identity is recorded; approved arguments cannot be swapped after the decision; the approval store is encrypted at rest and access to it is limited to the owning tenant
- [ ] The caller's identity and tenant come from the application, never from model output or tool arguments; every retrieval, session and budget check reads them from the context
- [ ] `StateUpdated` and checkpoints redact `deps` fields marked sensitive before export
- [ ] Provider and tool credentials are held as secrets and are absent from prompts, tool results and traces
- [ ] Secrets only from the environment or a secrets store; `.env.example` only in the repo

## F. Agent-side additions (from the deep-agent goal)

- [ ] Planning tool (`write_todos`) and virtual filesystem tools, with state inside the checkpointed run state
- [ ] "Capability" bundle: tools + instructions + state fields + optional hooks, accepted by `Agent`
- [ ] `step.before` and `step.after` hook points (for example, stop after the same tool call repeats three times)
- [ ] Summarisation as a hook on `llm.before`
- [ ] Approval requests show real tool arguments as readable text (no `[object Object]`)
- [ ] Approval rules that inspect arguments, not only tool names (needed for MCP gateways with one generic `call` tool)
- [ ] Tool spend counts toward `Budget`; stop a run when a prepaid balance is low
- [ ] MCP client: streamable HTTP, custom headers, OAuth later, pick a subset of a server's tools
- [ ] Structured JSON logs with `request_id`, `user_id`, `thread_id`; no secrets or raw personal data
- [ ] Typed run state (`deps`) on the run context, checkpointed, redacted, optional
- [ ] Handoffs: typed payloads validated at both ends, `max_handoffs`, a repeat limit (return trips allowed), only listed targets, one shared run context, a checkpoint at every handoff
- [ ] `ToolSource` convention (agents, retrievers, RAG pipelines and service bundles all offer `.as_tool()`), with build-time errors for duplicate tool names and missing keys
- [ ] History policy as an `llm.before` hook: token window, summaries, clearing old tool results; always followed by `validate_conversation`
- [ ] `Agent` signature reserved from slice 1; any argument whose feature is not built raises a clear error, never silently ignored
- [ ] MCP servers as tool sources: connect at run time, per-server `only`, `approve`, timeout and circuit breaker, tool names prefixed by server
- [ ] Tool guardrails (`input_guardrails`, `output_guardrails` on a tool or a whole `ToolSource`): allow, block with a readable message, or redact; traced
- [ ] `AgentResult`: aggregated cost, steps, attempts, routing and trace id; compact repr; agent config never repeated per step; secrets redacted
- [ ] Additive-only rule: no change to a current public signature without the owner's approval
- [ ] Graph information on events and spans (flow and node id, iteration, edge taken, branch reason, handoff target): defined as part of the event schema before the Agent and Flows are built, with redaction applied to payloads shown in the graph
- [ ] Agent guardrails: input on the first agent of a chain, output on the last, `GuardrailTripped` with the guard and reason, traced; input guards run alongside the model call where possible

## G. Deployment and cross-framework checks (before the reference system is called done)

These belong to the reference production system and the comparison (roadmap Stage 9.5).

- [ ] Health and readiness endpoints; graceful shutdown (finish or checkpoint in-flight runs); migrations for session, checkpoint and trace stores
- [ ] Configuration only from environment and `llm.yml`; secrets from a secrets store; no key in the image
- [ ] Several workers behind a queue sharing Redis or Postgres state; a recorded load test (throughput, p50 and p95 latency, cost, memory)
- [ ] The section D chaos tests run against the deployed system, not only the mock transport
- [ ] Alerts on error rate, cost per run and budget exhaustion; rollback steps; a runbook for each failure the chaos tests cover
- [ ] The same chaos tests run against the other frameworks in the comparison (LangGraph, OpenAI Agents SDK, and two more), same models, tools and budgets, results published with raw data, including where Orqestra loses
- [ ] Kill the process mid-run on each framework and record whether it resumes without repeating a side effect

## H. Harness hardening (files, context, skills, memory, subagents, cache)

Added with the harness work (roadmap Stage 3 "Context management" and "Harness parity"). Each item is a test or a security rule written when its feature lands. Nothing here is built.

**Folder file tools (toolkit)**
- [ ] Confinement tests for every tool (`read_file`, `write_file`, `edit_file`, `glob`, `grep`, `list_dir`): `..`, absolute paths, a symlink inside the folder pointing outside, a symlink created after the agent started, case tricks on Windows, long paths and drive letters, Unicode lookalike separators; all refused with the same error and no file touched
- [ ] `edit_file`: no match, two matches, an overlapping match, `old` equal to `new`, a file changed between read and edit (refuse and say so), CRLF versus LF; a failed edit never leaves a half-written file (write to a temp file, then rename)
- [ ] `glob` and `grep` on a large tree stop at `max_results` and a time limit, skip binary files and ignore patterns, and never follow a symlink out of the folder
- [ ] Read-only mode exposes no tool that can change a file, even if the model asks for one by name
- [ ] The same prompt and tool calls give the same results on `LocalFiles`, `MemoryFiles` and the sandbox backend (shared conformance test)

**Files and permissions**
- [ ] Path safety: `..`, absolute paths, encoded paths and symlinks cannot leave a backend root, on every backend including the sandbox one
- [ ] Overwrite without `overwrite=True` is refused; size and count caps return a readable error; every file change is an event with path, size and hash
- [ ] Path permission rules: first match wins; `deny` blocks in the file tools and the sandbox file tools; `interrupt` goes through the normal approvals lifecycle (survives a restart); a subagent with its own rules replaces, not merges, the parent's
- [ ] `execute` / `run_python` without a sandbox returns a tool error and never runs on the host
- [ ] Files in run state survive a kill and resume; a database-backed file store is isolated per tenant (a path from one tenant never resolves in another)

**Context management**
- [ ] A 200-turn mock run stays under `max_tokens`; fill level appears on every span
- [ ] Offload: the stored result is byte-identical to the tool output; the preview is labelled; untrusted tagging carries over to the file; reading it back is a counted, traced tool call
- [ ] Clearing: a tool call is never left without its result; "patch dangling tool calls" fixes histories after a crash, a cancel or a rejected approval
- [ ] Compaction: the original history is saved before it is replaced; a crash between the two steps leaves a valid history; a failed summary keeps the old history and the run continues with a warning; the summary keeps the goal, plan, ids and numbers, and every approval or rejection; a pending approval and the system prompt are never removed; the summary model's cost is charged to the budget; a summary cannot carry an injected instruction as an instruction (it is stored as a summary message, not a system message)
- [ ] Context-too-long from the provider triggers one compaction and one retry, not a failed run
- [ ] Cache layout: two consecutive calls share an identical prefix up to the last stable turn; nothing time-based or random is in the prefix; cache read and write tokens are priced separately; a cache problem never fails a call
- [ ] Same run on three providers keeps the same facts after compaction

**Skills, memory, profiles**
- [ ] Skills: not loaded until asked; a duplicate name fails at build time except across layered sources, where the later source wins and the trace says so; a skill from an unconfigured or fetched source is untrusted and cannot grant tools or approvals; skill scripts run only in a sandbox
- [ ] Memory: a remembered fact is shown as a fact and never obeyed as an instruction; memory for one tenant is never retrieved for another; `forget_user` removes memories, derived summaries and cached embeddings; writes to memory can require approval; `AGENTS.md` memory is size-capped and cannot override the system prompt
- [ ] Profiles: user arguments always win; the applied profile is listed in the trace; a profile cannot disable a protected step

**Delegation**
- [ ] Subagent inheritance as specified (approvals, file permissions, guardrails, budget, deadline, cancellation, tracing); tenant and user cannot be overridden by the model; a compiled or remote subagent does not inherit and says so at build time
- [ ] Subagent depth and parallel limits hold; a subagent's cost and tokens roll up into the parent's budget and trace
- [ ] Background subagents: a child survives a parent restart; its result arrives exactly once; cancelling the parent cancels attached children; `max_live` is enforced; a remote child with a bad URL or dead server becomes an error result

**Response cache**
- [ ] Never serves one tenant's answer to another; never used when a side-effecting tool call is involved; a hit costs zero and is marked on the span; cache backend failure falls back to a normal call

**Prompt and stack**
- [ ] `prompt_preview()` matches what the provider received and contains no secret
- [ ] Excluding a protected step raises; excluding a name that does not exist raises; hook order is deterministic and listed in the trace
- [ ] `debug=True` never prints a secret or unredacted content

**Skills ecosystem**
- [ ] An untrusted skill cannot grant a tool, change approvals or guardrails, or run a script outside a sandbox; a skill from a git URL or index is untrusted until the user marks it trusted or reviewed
- [ ] Install shows requirements and scripts first and enables nothing by default; the lock file pins version and content hash; a changed hash on update is shown, never applied silently
- [ ] The scanner flags: network or secret access in scripts, instructions that override the system prompt or ask to hide actions, oversized skills, missing tool requirements; a flagged skill is blocked in strict mode
- [ ] Two packs with one skill name resolve in the declared order and the trace names the winner; an unknown frontmatter field is ignored, not an error
- [ ] Skill and pack content is treated as data for logging: no secret in the skill text is ever sent to a trace; a yanked version cannot be installed fresh and warns on use
- [ ] Pack presets never auto-grant tools; a preset asking for a tool the agent lacks fails at build time with a clear message

**Trace page and evaluators**
- [ ] Opening, switching and closing the trace drawer never loses the list's filters, sort, selection or scroll position; Esc, the close button and clicking another row all behave the same on a keyboard
- [ ] Every control that needs the cloud is visibly marked in local mode and never silently does nothing; a locked evaluator template explains why
- [ ] A code evaluator that raises, hangs or returns a non-score is recorded as a failed evaluation with the error, and never breaks the table or the trace view
- [ ] Re-running an evaluator appends scores (history kept); the column shows the latest; deleting an evaluator keeps past scores readable
- [ ] The page works with 10,000 traces in the local store: paged queries, no full-table load in the browser

**Africa adoption checks**
- [ ] Offline and slow-network test: with the network cut or throttled, local tracing, the CLI and the trace page still work; model calls fail with a clear, retryable error; a resumed stream does not duplicate text
- [ ] Crash-safe local store: kill the process mid-write, restart, no corrupt database and no lost completed spans
- [ ] Per-language token and cost accounting is recorded; currency conversion uses a dated rate and says so
- [ ] Money-moving tools in a sandbox mode by default, idempotency key required, approval required above a threshold; replaying the same request never pays twice
- [ ] National-ID and phone redaction guards have tests with false-positive cases (an 11-digit phone number must not be treated as a BVN, or the rule must say it may be)
- [ ] Deleting a user's data removes it from traces, memory, datasets and exports, and a test proves it

**Tracing and client** (acceptance tests 1 to 12 are listed in `TRACING_REFERENCE.md` section 13)
- [ ] Exporters never raise into user code and never block a run: a dead, slow or erroring exporter (cloud, OTLP, Langfuse, LangSmith, console, a custom one) leaves the run result, latency and the local store unaffected; a full queue drops the oldest spans and counts the drops; `client.health()` shows it
- [ ] Redaction runs before every exporter, including custom ones; a secret placed in a prompt, a tool argument, metadata or an exception message never appears in any exporter's output; `capture="metadata"` and `"none"` leave no content in any store
- [ ] Precedence of settings is exactly as documented (per-call, arguments, environment, file, defaults); a cloud-enforced minimum privacy mode cannot be loosened by the SDK
- [ ] `CloudRequired` is raised for cloud-only methods in local mode with a message that names the fix; no cloud method silently does nothing
- [ ] `flush()` returns what could not be sent; flush at exit is bounded; spans from a crashed process that were already in the local store are not lost
- [ ] Context propagation: spans started inside a traced function are children across `await`, threads that use `oq.copy_context()`, and handoffs; two concurrent runs never mix spans
- [ ] Sampling: the decision is made once per trace; `always_keep` retains errors, slow runs and approvals; a sampled-out trace writes nothing to any exporter but still counts in usage totals
- [ ] The default tracing mode writes nothing outside `ORQESTRA_HOME`, makes no network call, and works with the network disabled

**Run API (`invoke` family)**
- [ ] `invoke` and `ainvoke` return the same `AgentResult` for the same mock run; `await agent(...)` equals `ainvoke`
- [ ] `invoke` / `stream` / `batch` called from inside a running event loop raise `SyncInEventLoopError` (no deadlock, no hang) with a message that names the async method
- [ ] Ctrl-C (cancellation) during `invoke` cancels pending tool calls, writes a checkpoint, and leaves no orphan task or thread
- [ ] `batch`: results keep input order; one failing item does not stop the others; `max_concurrency` is respected; the shared `Budget` is enforced across items; each item has its own run id and trace
- [ ] `stream`: events arrive in order; a slow consumer applies backpressure instead of growing memory; closing the iterator early cancels the run
- [ ] Per-call options replace defaults for that run only and never leak into the next call; `config=oq.RunConfig(...)` and keyword options give identical results
- [ ] `llm.invoke`, `llm.ainvoke`, `tool.invoke`, `tool.ainvoke`, `flow.invoke` behave as aliases of their existing counterparts (`chat`, `achat`, the tool call, the flow run); existing names still work unchanged

**Exit test:** a research run that reads 40 large pages finishes under its token budget with offloading and compaction on; killing the process in the middle of a compaction and resuming gives a valid history and the same final facts; a path-denied write is refused inside the sandbox; a background child survives a parent restart.

## Bash tool and sandbox (add to the toolkit checks)

- [ ] `bash` with no sandbox returns a tool error to the model and runs nothing; a test proves no subprocess is started on the host
- [ ] Timeout kills the whole process tree; output is capped (head and tail), `timed_out` and `truncated` set; huge output does not blow memory
- [ ] Deny list blocks `rm -rf /`, fork bombs and writes outside the mount even when approval is granted; the sandbox, not the deny list, is what the escape tests target (no host path, no network when `network=False`, no secrets in the environment)
- [ ] `Sandbox.local`: environment scrubbed (no `*_API_KEY`), cwd confined to the folder by default, approval required per command, refused with `ORQESTRA_ENV=production`; works on Windows PowerShell and POSIX
- [ ] Prompt injection: text returned by a command or a file cannot trigger a further `bash` call without the approval path
- [ ] Every call traced with command, exit code, duration and byte counts; command text and output follow capture mode and redaction

## Trace page content rendering (`TRACING_REFERENCE.md` section 2.7)

- [ ] XSS corpus: `<script>`, `<img onerror>`, `javascript:` and `data:` links, HTML in table cells, headings, link text and code, SVG, unclosed tags, very long lines; nothing executes and the raw text stays visible in the Raw view
- [ ] Links: only `http` and `https` become links, always with `rel="noopener noreferrer"` and a new tab; remote images are never fetched automatically
- [ ] Markdown edge cases render without breaking the page: ragged tables, pipes inside code, empty cells, 1,000-row table, deeply nested quotes, a 1 MB message (clamped, no freeze)
- [ ] Raw and Rendered show the same text; capture `metadata` shows "Content not stored", not an empty box
- [ ] `UNSET`, missing model and missing cost show as "not reported", never `0`, `OK` or a blank; keyboard use: collapsible sections reachable and toggled with Enter and Space; screen-reader names on the toggles and the Raw button

## Signal and evaluation display (`TRACING_REFERENCE.md` section 2.8)

- [ ] Each Signal rule has a positive test and a negative test on recorded span fixtures (no false issue on a healthy project; the issue appears when the condition is created)
- [ ] Evidence is checkable: every count and every trace id in an issue exists in the store; a test recomputes them
- [ ] Mute and fixed states persist; a fixed issue reopens when a new matching trace arrives; muted issues never count in the tab badge
- [ ] Parallel-calls rule only fires when the calls really ran one after another (overlapping spans do not trigger it)
- [ ] No-evaluator rule respects evaluators added locally and in the cloud; scores on other spans count
- [ ] Neutral evaluation results never render as pass; human results are labelled; missing explanations show nothing rather than an invented sentence
- [ ] Issue text built from user content (titles, quotes) is escaped everywhere

## Home, Dashboards, Issues pages

- [ ] Every dashboard number is recomputed from stored spans in a test (counts, error rate, p50 and p95, cost, tokens) and matches the traces list for the same project and range
- [ ] Empty states: a new project with no traces shows an explanation, not blank charts or `NaN`
- [ ] Charts have a text alternative; colour is never the only signal (labels or legends on every series); all pages work at phone width and with the keyboard
- [ ] The Issues count in the sidebar equals the number of open issues in the list; mute and fixed update it at once
- [ ] Opening a trace from Home or a dashboard row selects the right project and trace, and closing returns to the page it came from

## Evaluators page, span filter, judge step and feedback

- [ ] A span-name filter matches exactly (case-insensitive); traces without the span show "not applicable" and are excluded from the pass rate, never counted as pass or fail
- [ ] Pass rate on the Evaluators page equals the count of passing scores over scored traces, and the trace count beside it is correct; a paused evaluator keeps its history but scores nothing new
- [ ] Run now appends scores and never edits older ones; a failed run leaves the list unchanged and says why
- [ ] The judge connection check sends one tiny call, reports the provider's real error, and never prints or stores the key; local mode sends nothing to Orqestra
- [ ] Feedback (Good, Needs work, labels) becomes a `Score(source="user")`, shows as a human chip on that span only, and the same span id in a different trace is unaffected
- [ ] `scores.add_many` validates each item, reports bad items by index, caps at 1,000 per call, and is safe to retry
- [ ] Home free-text never returns an invented answer when no model is connected; suggestion chips use stored data only

## AI integrations panel and filter builder

- [ ] Add Integration is disabled until a key (or Ollama address) and the terms box are set; the key field is hidden by default and never logged
- [ ] Test Integration shows the provider's own error for a bad key and the real latency for a good one; the key is never echoed back
- [ ] Editing keeps the saved key when the field is left empty; removing an integration makes dependent judge evaluators show "Needs provider key" and stop running
- [ ] Every filter operator is tested against the example data, including case rules, `%` and `_` wildcards, empty and exists; removing a chip updates matches at once
- [ ] Label scores stored on a judge result match the label chosen; two labels with the same score are rejected
- [ ] Menus and the panel work with the keyboard, close on Escape, and the integration panel closes before the task screen

## Evaluator task configuration

- [ ] The example row shown in step 2 is the row selected in step 1; changing scope, span kind, span name or range keeps the selection only if it still matches
- [ ] A rule shows its real result on the example; a judge never shows a result without a call (the prototype states that it did not run)
- [ ] Run is blocked with a clear message when a judge has no model; Save works without one and the evaluator shows "Never" until it runs
- [ ] Closing with Escape or Discard creates nothing; the provider dialog closes first when both are open
- [ ] The trace header has a single row of controls, keyboard order is preserved, and previous or next still work at phone width

## Orqy assistant and provider keys

- [ ] A saved key never appears in traces, logs, exports, the assistant's context, error messages or the page source after save; only the last four characters are shown
- [ ] With no provider connected, skills still answer from stored data and are labelled "no model was used"; free text never returns an invented answer
- [ ] The assistant sees only the page, trace and span in its context chips; closing a trace removes the trace and span chips at once
- [ ] Privacy modes apply: with `metadata` or `none` capture the assistant receives no bodies; redacted fields stay redacted in everything it shows
- [ ] Removing a key makes dependent judge evaluators show "Needs provider key" and stop scoring; nothing falls back to another provider silently
- [ ] The panel works with the keyboard (Ctrl or Cmd + J, Escape closes the providers dialog), at phone width (full screen), and keeps its conversation while the user changes pages
- [ ] Assistant model calls are traced and costed in a separate internal project and never mixed into user traces
- [ ] In Cloud every key use is in the audit log; a viewer role cannot add or remove keys

## I. Other frameworks (before `FRAMEWORK_INTEGRATIONS.md` F6 and any deploy of foreign code)

Details and the full test list: `FRAMEWORK_INTEGRATIONS.md` sections 7 and 10.

- [ ] Fixture replay per mapper (Claude Agent SDK, OpenAI Agents SDK, OpenInference, GenAI, generic); an older and a newer framework version both pass; an unknown span name becomes `basic` and never raises
- [ ] OTLP protocol: protobuf and JSON, gzip, partial success, `429` with `Retry-After`, oversize, malformed, empty
- [ ] Same batch twice gives the same stored spans; child before parent; parent never arrives (flagged, attached after the quiet period)
- [ ] Privacy enforced server-side: capture `metadata` and `none` strip bodies from every convention even when the sender included them; redaction patterns apply; a secret-looking attribute is never stored or rendered
- [ ] Tenant isolation: a key for project A cannot write to project B through headers or resource attributes
- [ ] Hostile payloads: huge attribute counts, deep nesting, HTML or script in names and values (escaped everywhere), invalid UTF-8
- [ ] An adapter whose exporter raises, hangs or fills its queue does not slow or fail the host agent
- [ ] Cost is computed only from known model plus tokens; otherwise `None`, never `0`
- [ ] Foreign agent deploy (D1 to D3): runs with no platform secrets, egress allow-list enforced, resource limits enforced, kill and restart tested, and the console states what is not promised (durable resume, approvals) for that framework

## Gate

Before Agent slice 1 starts: section D tests written and passing, section A interfaces defined (in-memory defaults are enough),
and the section E audit done. Section G applies to the reference production system, not to Agent slice 1.
Section H applies when the harness features it tests land (Stage 3). Its path-safety, no-host-execution and tenant-isolation items are part of the pre-slice-1 security audit once the file tools exist.


## Own-traffic rate and concurrency limits (added 2026-10-29)

Today only the provider's 429 is handled (`Retry`, `Retry-After`, health cooldown). Nothing holds our own calls back, so a burst of 200 calls all go out. The fix is one `RateLimiter` and one `ConcurrencyLimiter` in the `LLM` call path (not in each provider), with no limit by default so existing code is unchanged. A call over the limit waits, bounded by the deadline. A 429 lowers the pace for a while. Tests: burst of 200 calls under a 60 per minute limit; limit plus deadline; limiter shared by two `LLM` objects; 429 storm with the limiter on.
