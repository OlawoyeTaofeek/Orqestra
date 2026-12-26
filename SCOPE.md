# Orqestra scope: what we are building to be one of the best

This file tracks the big picture: which features of LangChain/LangGraph, LlamaIndex and Pydantic AI we want, what we do better than them, and how far we are.

- `ROADMAP.md` holds the detailed design and order of each stage. This file does not repeat it; the **Stage** column points there.
- `ARCHITECTURE.md` holds the rules every line of code follows.
- Written 2026-12-17, updated 2026-12-18 (steps 2 and 3). Status comes from the code on that date, not from plans.

**Status:** `[x]` built and tested · `[~]` partly built · `[ ]` not started
**NEW** means the feature was missing from `ROADMAP.md`; the stage shown is where it belongs.

---

## 1. The goal in one sentence

> The AI SDK people trust when an AI handles real money: it never does a risky action twice, never goes over budget, survives a crash, and shows everything it did. Built for Africa, usable worldwide.

We match the big three on what most teams use. We beat them on safety, cost and African services. We do not copy every feature.

---

## 2. What makes Orqestra different

These come first. A parity feature never delays one of these.

### D1. Never do a risky action twice

- [x] A tool with side effects is not retried automatically
- [x] A payment that times out stops the run as "outcome unknown" (`ToolOutcomeUnknownError`)
- [x] **NEW** A connection dropped mid-payment is also "outcome unknown". The model hears "failed" only when it is certain nothing happened (no connection, a 4xx refusal, invalid arguments, or a `ToolError` the tool raised itself)
- [x] **NEW** An idempotency key for every side-effecting call, the same key after a crash or resume, passed to the payment provider; `idempotency_key=` on the tool gives a business key (one refund per order, across runs)
- [x] `IdempotencyStore`: a repeated request returns the first result (hardening gate). In memory, and SQLite for restarts and several workers on one machine
- [x] **NEW** Reconciliation: `@oq.tool(side_effects=True, check=find_payment)` returns `Outcome.done / not_done / unknown`. An unknown outcome is checked before anything is retried; a claim left by a crash is checked, never repeated
- [x] **NEW** Undo steps: `undo=` on the tool; `ToolLoop(undo_on_failure=True)` reverses a failed run's actions, newest first; a failed undo raises `CompensationError`
- [ ] Redis or Postgres `IdempotencyStore`, for workers on several machines (Stage 10)

**Proof:** kill the process at every point of a payment, 1,000 times. The customer is charged exactly once or the run says "unknown". Never twice. **Passes (2026-12-18):** `tests/unit/tools/test_never_twice.py` interrupts 4 × 1,000 payments in memory (with and without a check, with and without a gateway that deduplicates), 200 on SQLite, and kills 3 real processes with `os._exit`. None was charged twice; with a check, all ended charged exactly once.

### D2. Survive crashes and wait for people (Stage 4)

- [x] Approval before a tool runs: approve, change the arguments, or refuse
- [~] State saved after every tool round (`Agent(checkpointer=oq.stores.SQLiteCheckpointer(...))`; SQLite and memory built, Postgres not yet). Tested offline: a run that crashes mid-way resumes from the last saved round (`tests/unit/agents/test_durable.py`). Not checked live with a model yet
- [~] Pause for days without keeping a process alive, then continue from the exact step: an approval with no one to answer pauses the run (`result.paused`, `result.pending_approvals`); `agent.resume(run_id, {approval_id: True})` continues in a new process. Tested offline, including a payment made exactly once after a crash. Not checked live yet
- [ ] Replay and fork from any step
- [ ] **NEW** Optional adapter for an outside engine such as Temporal or DBOS, for teams that already run one

**Proof:** a refund waits for a manager, the process is killed, the manager approves three days later, and the refund happens once. **Partly shown (2026-12-18, offline, fake model):** pause, restart in a new process, approve, and the side-effecting tool runs once, also after a crash between saves. Waiting three real days and a live model are not tested.

### D3. Budgets that really hold

- [x] Cost on every response; an unknown price is shown as unknown, never $0
- [x] A budget stops the next call before it is made
- [x] **NEW** Reserve the worst-case cost before each call and settle it after; a call without `max_tokens` is capped to what the budget covers; tool calls are counted atomically
- [x] One budget shared by many workers (`BudgetStore`, hardening gate): in memory, and SQLite for several processes; holds left by a crashed worker expire
- [x] **NEW** The `budget:` section of `llm.yml` applies to every run a client starts by itself
- [x] **NEW** A cost limit refuses a model with no known price (`unpriced="allow"` to count its tokens only)
- [ ] Redis `BudgetStore` for workers on several machines (Stage 10)
- [ ] Tool costs count too (Stage 2.5)
- [ ] Limits and reports in NGN, KES, GHS and ZAR, with a dated exchange rate

**Proof:** 500 parallel calls against a $5 budget never spend more than $5 plus the known estimate error. **Passes (2026-12-18):** `tests/unit/core/test_budget_reservations.py` sends 500 calls at once with random answer lengths (three seeds); the total stays at or under $5, and four processes sharing one SQLite budget spend exactly its limit.

### D4. Show everything, lock nobody in (Stages 5 and 9)

- [x] Typed events for every run, model call, tool call, retry and fallback
- [x] Every response says which model answered and why
- [~] Live terminal view of a run (`oq.observability.ConsoleView`): agents, streamed model text, tool calls with arguments and output, hand-offs, cost per agent. Checked live on OpenAI with example 10 (2026-12-18)
- [x] Stored traces, offline, no account: `oq.observability.trace(agent, SQLiteTraceStore("traces.db"))`; one span per agent, model call and tool call, nested exactly (a tool call that runs an agent holds that agent's calls); secrets masked by name and by shape before storing; `orqestra traces list` / `orqestra traces show ID` in the terminal. Checked on example 10 offline (2026-12-18)
- [~] Local trace page in a browser: `orqestra ui` (2026-12-19). Projects, trace list with search and filters, span tree with a waterfall, each model call's full messages and reply, routing and retries, approvals, handoffs and guardrails, sessions as conversations, cost and usage per model, tool and agent, scores from the page, live updates. Offline, standard library only. Rendered headless in Edge against real traces; replay, evaluators and monitors not built
- [x] Traces keep full model content by default (`capture="full"`; `"metadata"` keeps none), with project, environment, tags, session and scores
- [~] OpenTelemetry export (OTLP/HTTP JSON, GenAI and OpenInference attributes), with presets `OTLPExporter.langsmith()`, `.arize()`, `.phoenix()`. Payload tested offline; not sent to any of those services yet (no keys)
- [x] API keys are removed from provider errors
- [x] Input guardrails cover every path to a model: `chat`, `stream`, `ToolLoop` and older history (fixed 2026-12-17; plain calls used to skip them)
- [ ] Full secrets and personal-data audit across events and traces (hardening gate)

### D5. Win Africa first

- [ ] Payment tools: Paystack, Flutterwave, M-Pesa. Built on D1, never before it
- [ ] WhatsApp as a channel, including voice notes; SMS and USSD later
- [ ] Guards for BVN, NIN, phone and account numbers
- [ ] Quality and token cost measured for Yoruba, Hausa, Igbo, Swahili and Pidgin
- [~] Poor networks: timeouts, retries and stream recovery before the first word are built; resumable uploads are not
- [x] Local models through Ollama

### D6. Prove it in public (Stage 9.5)

- [ ] The same tasks in Orqestra, LangGraph, LlamaIndex and Pydantic AI: crashes, timeouts, duplicate payments, cost and speed
- [ ] One command anyone can run, including the results where we lose

---

## 3. Features from the big three

**From** shows which framework is the main reference: LC = LangChain/LangGraph, LI = LlamaIndex, PA = Pydantic AI.

### Models

| Status | Feature | From | Stage |
|---|---|---|---|
| [x] | Many providers behind one interface, changed with one string | all | 0, 1 |
| [x] | Streaming, with retry and fallback before the first word | all | 1 |
| [x] | Typed output checked against a schema | all | 1 |
| [x] | Retry, fallback, and routing by priority or cost | LC, PA | 0 |
| [~] | Embeddings, images, speech, video (Hugging Face only) | all | 1.6 |
| [ ] | Any OpenAI-compatible server by URL; Azure OpenAI | all | 1.2, 1.3 |
| [~] | Repair: send a wrong typed answer back to the model, limited times (in `ToolLoop` and `Agent`; plain `chat` not yet) | PA | 1.4 |
| [ ] | Routing by speed, and "cheap first, strong if needed" | LC, PA | 1.5 |
| [ ] | Response cache | LC | 3 |
| [ ] | Batch API at lower cost | PA | 12 |

### Tools

| Status | Feature | From | Stage |
|---|---|---|---|
| [x] | Tools from Python functions, types and docstrings | all | 2 |
| [x] | Parallel calls, timeouts, retries, guards, call limits | LC, PA | 2 |
| [x] | Tool loop with step limit, cost limit and loop detection | all | 2 |
| [~] | MCP client (stdio and Streamable HTTP), so thousands of existing tools work. Speaks 2026-07-28 (stateless: `server/discover`, `_meta` on every request, `Mcp-Method`/`Mcp-Name`/`Mcp-Param-*` headers, no session) and falls back to the `initialize` handshake of 2025-11-25 and earlier, like the official Python SDK's `auto` mode. Tested against fake servers of both kinds; a real 2026-07-28 server not run yet. Multi round-trip requests (`input_required`) are refused with a clear error | all | 3 (moved from 8) |
| [~] | Ready-made tools (`oq.toolkit`): web search (Tavily, Exa, Brave, Firecrawl, SearXNG, DuckDuckGo, your own), read page, Wikipedia, arXiv, files, JSON/CSV queries, time, calculator, HTTP API, ask_user, transcribe, finish, bundles (Tavily, Exa, Firecrawl), hosted tools (`oq.hosted`); `run_python` (Docker sandbox: no network, read-only, non-root, memory/CPU/process/time limits; checked live 2026-12-18), `web_search` falls back to Wikipedia when DuckDuckGo refuses; not built: bash, the deep-agent preset | all | 2.5 |
| [ ] | Provider-hosted tools: web search, code execution | all | 2 |
| [ ] | **NEW** Tools generated from an OpenAPI file | LC | 2.5 |
| [ ] | **NEW** Use existing LangChain and LlamaIndex tools as they are | - | 2.5 |
| [ ] | **NEW** Tool search: load tools only when needed, for agents with hundreds | PA | 3 |
| [ ] | **NEW** Code mode: the model writes one script that calls many tools, only in a sandbox | PA | 8 |

### Agents

| Status | Feature | From | Stage |
|---|---|---|---|
| [x] | `oq.Agent`: instructions, tools, typed input and output, limits, streaming, batches | all | 3 |
| [x] | Typed dependencies passed to tools (`deps`, `deps_type`, `ToolContext[Deps]`) | PA | 3 |
| [x] | Sessions: memory, SQLite, Postgres, Redis (one contract suite, real servers, safe under concurrent writes) | all | 3 |
| [x] | Sub-agents, agent as a tool, typed handoffs, with limits on handing back and forth | all | 3 |
| [~] | Hooks around every step (model and tool hooks exist; step hooks do not) | LC, PA | 3 |
| [~] | Long conversations: trim, clear old tool results, running summaries (built); offload big results | LC, PA | 3 |
| [ ] | Planning, files and skills for deep agents | LC, PA | 3 |
| [ ] | **NEW** Frontend streaming in a standard format (AG-UI, Vercel AI) | PA | 3 |
| [ ] | Voice and realtime | PA | 12 |

### Flows

| Status | Feature | From | Stage |
|---|---|---|---|
| [ ] | Typed graph: branches, loops, parallel work, subgraphs | LC | 4 |
| [ ] | Human step that pauses the flow | LC | 4 |
| [ ] | Time travel: replay or fork from a saved step | LC | 4 |
| [ ] | **NEW** Durable plain Python: `@oq.task` on normal functions, with no graph to draw | LC, LI | 4 |
| [ ] | Same flow in Python and YAML | - | 4 |

### Knowledge (RAG)

| Status | Feature | From | Stage |
|---|---|---|---|
| [ ] | Load PDF, Word, HTML, Markdown, CSV, web pages | LI | 6.1 |
| [ ] | Chunking by size, heading, page or meaning | LI | 6.1 |
| [ ] | Scans and tables through a layout parser | LI | 6.1 |
| [ ] | Vector stores: SQLite, pgvector, Qdrant, Chroma, Pinecone | all | 6.3 |
| [ ] | Keyword + vector search, then reranking | LI | 6.4 |
| [ ] | Answers with citations to the page | LI | 6.4 |
| [ ] | Retriever as an agent tool; agentic RAG | all | 6.4 |
| [ ] | **NEW** Incremental updates: re-index only changed files, remove deleted ones | LI | 6.1 |
| [ ] | **NEW** Find small chunks, return the larger section around them | LI | 6.4 |
| [ ] | **NEW** Typed extraction from documents: invoice, receipt, ID card to a Pydantic model | LI | 6.1 |
| [ ] | **NEW** Questions over a SQL database, read-only by default | LI, LC | 6.4 |
| [ ] | **NEW** Knowledge graph index, as an optional extra | LI | 6, last |
| [ ] | Long-term memory across conversations | LC, PA | 6.5 |

### Safety, quality and operations

| Status | Feature | From | Stage |
|---|---|---|---|
| [~] | Guardrails (hooks work; ready-made guards do not exist) | LC, PA | 5.2 |
| [ ] | Versioned prompts | LC, PA | 5.3 |
| [ ] | Datasets, scorers and experiments; CI fails on a regression | all | 7 |
| [~] | Offline testing (`FakeProvider` exists; record and replay does not) | PA | 4 |
| [~] | Sandbox for code (`oq.toolkit.run_python`, Docker; a plain subprocess only when asked for); browser tools not built | LC, PA | 8 |
| [ ] | Command line tool and local UI | LC | 9 |
| [ ] | Deploy an agent as an API | LC, LI | 10 |

---

## 4. Build order

This follows the stage order in `ROADMAP.md` with three changes, each marked below. A step is finished only when its gate passes.

| Step | What | Gate |
|---|---|---|
| **1. Usable** (change: not in the roadmap; built 2026-12-17, live check of the examples done) | Licence, README with code, quickstart, 5 examples, tests on GitHub, a small public API | A new developer gets an answer from a model within 10 minutes, using only the docs |
| **2. Safe** (hardening gate, plus D1 and D3; built 2026-12-18, both proofs pass) | Dropped-payment fix, idempotency, reconciliation, strict budgets, checkpoint and session interfaces | The proofs of D1 and D3 pass |
| **3. Agent** (Stage 3; built 2026-12-18, gate passes) | `oq.Agent`, sessions, sub-agents, and MCP (change: moved up from Stage 8) | One agent runs unchanged on 3 providers with an MCP server |
| **3b. Toolkit** (Stage 2.5, first part; change: asked for by the owner on 2026-12-18, before step 4; gate passes) | `oq.toolkit` with sources, untrusted marking and paid-call budgets | A research agent answers with cited sources from live search and page reading on 3 providers |
| **4. Durable** (Stage 4) | Save, pause, resume, then flows | The proof of D2 passes |
| **5. Visible** (Stages 5 and 7) | Local traces, OpenTelemetry, ready-made guards, basic evals | One command compares two models on quality, cost and speed |
| **6. Real product** (change: pulled forward from Stage 9.5) | WhatsApp shop assistant with payments | A real business uses it for a month with no duplicate payment |
| **7. Knowledge** (Stage 6) | RAG, memory, document extraction | Hybrid search with reranking beats plain vector search on a labelled set |
| **8. Proof** (Stage 9.5) | Public comparison | Anyone can repeat the results with one command |
| **9. Platform** (Stages 8 to 11) | Sandbox, UI, cloud, visual builder, fine-tuning | Set when step 8 is done |

The ready-made toolkit (Stage 2.5) grows alongside steps 3 to 7, one tool at a time, when a step needs it.

---

## 5. What "done" means for any feature

1. Follows `ARCHITECTURE.md`: one-way layers, sync and async, lean base install.
2. `mypy --strict` is clean, and the public names are typed and documented.
3. Tests cover success, failure, timeout and cancellation. Anything touching a provider joins the conformance suite.
4. Proven live on at least 2 providers.
5. Fails loudly. Nothing is accepted and silently ignored.
6. Its cost, retries and decisions appear in events.
7. Has one short, working example in the docs.
8. Public changes are additive. After the first release, removing a name needs a deprecation period.

**Public API:** `orqestra` exports 49 everyday names at the top level (45 settled in step 1, plus `Agent`, `AgentResult`, `History` and `handoff` in step 3); everything else lives in modules such as `oq.errors`, `oq.events`, `oq.agents` and `oq.mcp`.

---

## 6. What we will not do

- Copy hundreds of thin integrations. MCP, OpenAPI and existing LangChain tools cover most of them.
- Hide prompts, retries or costs from the developer.
- Require an account, a cloud or our own tracing.
- Start cloud, fine-tuning, browser or computer use before step 8.

---

## 7. How we know it is working

| Measure | Target |
|---|---|
| Developers we do not know who built something with it | 10 before step 7 |
| Time from install to first answer | under 10 minutes |
| Duplicate side effects in the crash tests | 0 |
| Real businesses running on it | 1 after step 6, then 5 |

---

## 8. Live test record

| Date | Model | Live checks | Shop tasks | Cost of shop tasks |
|---|---|---|---|---|
| 2026-12-17 | `openai:gpt-4o-mini` | 6 of 6 | 5 of 5 | $0.00043 |
| 2026-12-17 | `gemini:gemini-3.5-flash-lite` | 6 of 6 | 5 of 5 | $0.00139 |
| 2026-12-17 | `together:deepseek-ai/DeepSeek-V4.1-Flash` | 6 of 6 | 5 of 5 | $0.00226 |

Shop tasks (`notebooks/orqestra_deep_test.ipynb`, Part 7): correct refund after policy and approval, honesty about a missing order, resisting an injected instruction, typed extraction, streaming. One run each, so this shows the SDK works with these models; it does not rank them.

**Step 3 gate (2026-12-18).** One agent definition, unchanged, on each model: a front desk hands a money question to billing, billing looks up two orders and adds the amounts with a tool from an MCP server (a real stdio process), and a second agent returns the bill as a typed object. Also checked live: a SQLite session that continues after a restart, an agent used as a tool inside a streamed run, and examples 07 and 08.

| Model | Handoff + MCP tool | Typed bill | Session after restart | Agent as a tool, streamed | Cost of the gate run |
|---|---|---|---|---|---|
| `openai:gpt-4o-mini` | pass | pass | pass | pass | $0.00023 |
| `gemini:gemini-3.5-flash-lite` | pass | pass | pass | pass | $0.00071 |
| `together:deepseek-ai/DeepSeek-V4.1-Flash` | pass | pass (after one repair) | pass | pass | $0.00104 |

The MCP server in the gate is Orqestra's own test server; connecting to a third-party server (`npx` or `uvx` packages) has not been run live yet.

**After step 3 (2026-12-18).** Checked live on the same three models:

| Check | `openai:gpt-4o-mini` | `gemini:gemini-3.5-flash-lite` | `together:deepseek-ai/DeepSeek-V4.1-Flash` |
|---|---|---|---|
| Travel assistant on live data (example 09: Open-Meteo, Wikipedia, guide agent as a tool, typed card, follow-up) | pass, Mombasa, $0.00105 | pass, Cape Coast, $0.00277 | pass, Kigali, $0.00604 |
| Handoff after a tool call to an agent with no tools | pass | pass | pass |
| Agent with a third-party MCP server (`mcp-server-time` via `uvx`): two tools, right answer | pass, $0.00032 | pass, $0.00100 | pass, $0.00123 |
| Research agent: live Tavily search, page reading, citations; search cost counted in the run | pass, $0.00957 (answer named an old meeting date) | pass, $0.01812 | pass, $0.01910 |
| `oq.hosted.web_search` with a toolkit fallback | pass: hosted, 3 searches, $0.030 | refused: HTTP 429, grounding needs a paid Gemini plan | pass: no hosted search, fallback used, $0.0355 |
| Example 10, research desk (3 agents, report written) | pass, 6 sources, $0.0136 | ran, but 0 sources: grounding refused and arXiv rate-limited; it cited a bare arxiv.org address, now flagged by the example | pass, 182 sources, $0.2815; arXiv rate-limited |
| Running summary in a PostgreSQL session recalls facts from a turn no longer shown | pass, $0.00014 | pass, $0.00038 | pass, $0.00104 |

---

## References

Official documentation read on 2026-12-17: [LangGraph durable execution and 1.0](https://www.langchain.com/blog/langchain-langgraph-1dot0), [LangGraph time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel), [LangGraph functional API](https://docs.langchain.com/oss/python/langgraph/use-functional-api), [LangChain middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in/index.html), [LlamaIndex component guides](https://developers.llamaindex.ai/python/framework/module_guides/), [LlamaIndex ingestion](https://developers.llamaindex.ai/python/framework/module_guides/loading/ingestion_pipeline/), [Pydantic AI overview](https://pydantic.dev/docs/ai/overview/), [Pydantic AI durable execution](https://pydantic.dev/docs/ai/durable-execution/overview/).
