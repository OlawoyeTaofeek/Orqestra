# Changelog

All notable changes to Orqestra. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the public API;
every such change is listed here.

## [Unreleased]

### Changed
- **PDF pages count from 0.** `metadata["page"]`, `hit.chunk.page`, `Citation.provider_data["page"]` and the `pages=`
  argument of `load_pdf` and `iter_pdf` start at 0. Text shown to people and models (`format_hits`, the search tool's
  passages) still says page 1 for the first page. Change filters such as `F("page") >= 5` to `>= 4`. Re-adding an
  existing PDF re-indexes it once, because its metadata changed.
- **Qdrant payloads are `{page_content, metadata: {...}}`**, the layout LangChain uses, instead of flat keys with the
  text in `_oq_text`. Every key is kept, inside `metadata`. Existing collections are still read and written in the old
  layout; drop and add again to convert one. Raw Qdrant filters on new collections name `metadata.<key>`.

### Added
- **Chains and prompt templates (`orqestra.chains`, also `oq.chains`).** `template(...)` builds messages with
  `{placeholders}` (literal braces as `{{ }}`; malformed placeholders refused when the template is created; missing
  values named), `partial(...)`, and `placeholder(...)` slots for chat history. `>>` joins templates, models,
  knowledge bases and retrievers, agents and functions into a `Chain`; `parse()` gives text, JSON or a Pydantic model
  (sent to the provider as structured output when it follows a model); `fn`, `parallel`, `passthrough` and
  `step(x, **options)` complete the set. Chains have `invoke`/`ainvoke`, `batch`/`abatch` (bounded concurrency,
  `return_exceptions`) and `stream`/`astream`, run in the active run context (one budget for every call in the
  chain), emit `ChainStepCompleted` and `ChainCompleted` events, and re-raise a step's own error with a note naming
  the step. New error: `TemplateError`. Chains do not yet branch, loop or resume (that is flows, Stage 4.2).
- **A complete PDF reader: `orqestra.knowledge.load_pdf` and `iter_pdf`.** Everything LangChain's `PyPDFLoader` has
  (the same metadata keys, `password=`, `mode="single"` with `pages_delimiter=`, `extraction="layout"`, text from
  images by OCR, lazy reading), plus: OCR that reads scanned PDFs (`ocr="rapidocr"`, new extra `orqestra[ocr]`,
  offline; or any function from image bytes to text), running headers, footers and page numbers removed
  (`strip_repeated=`), `section` and `section_starts` from the PDF's bookmarks (sections reach chunks and citations),
  `pages=` for a subset, web addresses, and bytes. PDF pages from `load()` and `kb.add()` now carry `page_label`,
  `total_pages`, the sections and the PDF's own `title`, `author`, `subject`, `keywords`, `creator`, `producer`,
  `creationdate` and `moddate`; `page` now counts from 0 (see Changed). PDF text now has invisible characters (soft hyphens,
  zero-width spaces) removed and repeated headers stripped, so re-adding an existing PDF re-embeds its pages once.
- `orqestra.knowledge.format_hits(hits)`: search hits as numbered passages for a prompt, labelled with title, section
  and page.
- Embedding calls now carry their cost (`usage.cost_usd`, with `price_source` and `price_checked_on`), computed from
  the catalog's per-million-token price, so `KnowledgeBase.add(...).cost_usd` reports what embedding cost. Unpriced
  models still report `None`.
- `QdrantStore.sync_client`: Qdrant's own synchronous `QdrantClient`, connected to the same server with the same key
  and timeout, for Qdrant-specific calls (`get_collection(...).points_count`, `scroll`, `count(exact=True)`).
  (`ChromaStore.client` is already chromadb's synchronous client.)
- **Knowledge (`oq.knowledge`): search your own documents, and give the search to an agent.** `KnowledgeBase` adds
  files, folders, web pages and texts, and searches them by meaning (`mode="dense"`), by words (`"keyword"`, BM25) or
  both fused by rank (`"hybrid"`, the default when available), with maximal marginal relevance (`mmr=`), `min_score=`
  and metadata filters. `kb.as_tool()` and `Retriever.as_tool()` give an agent a search tool whose passages are marked
  untrusted and returned as citations; the model chooses only the question. Adding is idempotent (unchanged documents
  are skipped, changed ones replaced, a crash part-way is repaired by the next add), a collection refuses another
  embedding model (`EmbeddingMismatchError`), tenants are isolated by the run context's `tenant` attribute
  (`require_tenant=True` to insist), embedding calls count against the run's budget, and each add and search emits a
  trace event (`KnowledgeIndexed`, `KnowledgeSearched`; the question itself is not recorded).
- Five vector stores behind one `VectorStore` interface: `MemoryStore` and `SQLiteStore` (BM25 keyword search through
  SQLite FTS5) with nothing to install, `FaissStore` (`orqestra[faiss]`), `QdrantStore` (`orqestra[qdrant]`) and
  `ChromaStore` (`orqestra[chroma]`). Stores without keyword ranking get a keyword index beside them
  (`keyword_index=`, `rebuild_keyword_index()`). Other databases plug in through the `orqestra.vector_stores` entry
  point, and `orqestra.knowledge.testing.check_vector_store` is the conformance kit every store passes.
- Metadata filters with one meaning on every store: `F("year") >= 2024`, `&`, `|`, `~`, `is_in`, `not_in`, or the
  same as a dictionary (`{"year": {"$gte": 2024}}`). Operators a store cannot run are refused before any call
  (`UnsupportedFilterError`).
- Splitters (`split.recursive`, `by_sentence`, `by_heading`, `by_characters`, `whole`; sizes in characters or any
  `length` function), each chunk keeping its character positions for citations. Loaders for text, Markdown, HTML,
  CSV, JSON, JSON Lines and PDF (`orqestra[pdf]`, one document per page), folders (unreadable files are reported, not
  lost) and public web pages. Embedders: `ModelEmbedder` (batches, caches, charges the budget, query and document
  prefixes) for any provider that serves embeddings, `FunctionEmbedder` for your own model, `HashingEmbedder` for
  offline tests.
- Qdrant ranks keywords itself: BM25 on a full-text index (`TextQuery`, Qdrant 1.20+) or BM25 sparse vectors with
  Qdrant's IDF (older servers); `keyword="auto"` picks. It works with Qdrant Cloud's strict mode: the knowledge base
  indexes the fields it filters on (`indexes=` for yours, the tenant field with `is_tenant=True`), and a filter refused
  for a missing index creates it and runs again (`auto_index=True`). Also gRPC (`prefer_grpc=True`), `host=`/`port=`,
  `on_disk=`, retries with backoff for connection failures, timeouts, 429 and 5xx, a clear message for a refused API
  key, and `health()`. Tested against a Qdrant 1.21 server in Docker.
- Chroma: `ChromaStore.cloud(...)`, tenants and databases (`tenant=`, `database=`, `create_database=True`), Chroma
  Cloud's published limits checked before any call (300 records per write, split automatically; 300 results; 8 filter
  conditions; 16,384 bytes per chunk; 32 metadata keys), the server's own batch limit read from it, paged reads and
  counts, retries, `health()`, and a client made on first use. Native BM25 on Chroma Cloud (`keyword="native"`) is
  built but not yet tested against Chroma Cloud. Tested against a real Chroma server (`chroma run`).
- Splitters: `split.code(language)` for 31 languages (keeping decorators and doc comments with their definitions),
  `split.markdown`, `split.by_tokens` and `split.tokens(...)` (tiktoken or any tokenizer), `split.semantic(embedder)`
  (cuts where the topic changes; its embedding cost counts in `AddResult` and the budget), `keep="start"` separators,
  sentence ends that skip abbreviations and initials and cover Arabic, Devanagari, Ethiopic and CJK stops, and
  `by_heading` that ignores `#` inside code blocks, reads underlined headings and skips front matter.
- `tests/integration/test_vector_stores_live.py`: the conformance kit, strict mode and a full knowledge-base round
  trip against your own Qdrant, Chroma or Chroma Cloud (`OQTEST_QDRANT_URL`, `OQTEST_CHROMA_HOST`,
  `OQTEST_CHROMA_CLOUD`, `OQTEST_EMBEDDER`).
- New errors: `KnowledgeError`, `EmbeddingMismatchError`, `UnsupportedFilterError`, `DocumentLoadError`.
- `examples/11_knowledge_base.py` and `docs/guides/knowledge.md`.

### Changed
- The empty `orqestra.rag` placeholder package is gone; knowledge lives in `orqestra.knowledge`.
- The `qdrant`, `chroma` and `faiss` extras now install their client libraries; a new `pdf` extra installs `pypdf`.
- A SQLite store given `":memory:"` now suggests the matching in-memory store for any kind of store, not only budget
  and idempotency stores.

### Fixed
- Embedding calls were never retried: one dropped connection failed a whole `kb.add(...)` or search. They now retry
  like chat calls (`llm.retry`, or `oq.media.embed(model, retry=Retry(...))`), with `RetryExhaustedError` when every
  attempt fails.
- An encrypted PDF with a password other than the empty one failed later with a confusing error: pypdf reports a
  wrong password by its return value, which was not checked. It now says the PDF is password-protected and to pass
  `password=` (or that the password is wrong).
- PDF text: ligature characters (`ﬂ`, `ﬁ`, `ﬀ`, `ﬃ`, `ﬄ`) become plain letters, and words hyphenated across a line
  break are joined, unless the hyphenated form appears elsewhere in the same PDF (so "half-\nprecision" stays
  "half-precision"). Keyword search could not find such words before ("floating" was stored as "ﬂoating").
- Gemini 3.5 Flash-Lite and 3.6 Flash now refuse `temperature`, `top_p` and `top_k` with `UnsupportedParameterError`,
  as 3.8 Flash already did. Google has deprecated them for these models and ignores in-range values without a warning,
  so a `temperature=0` was silently ignored. Their catalog entries now say `temperature: false`.
- `KnowledgeBase.delete(source)` removes every document read from that source (all rows of a CSV, items of a JSON or
  JSON Lines file, pages of a PDF), for the current tenant only. Before, it matched nothing for files that load as
  several documents, and said nothing. Qdrant collections also get an index on `_source`, so this works under Qdrant
  Cloud's strict mode.
- A vector store given a dictionary as a filter says to convert it with `to_filter(...)` (or to search through a
  knowledge base), instead of failing with `TypeError: 'builtin_function_or_method' object is not iterable`.
- The `qdrant` extra needs `qdrant-client>=1.20` (was `>=1.15`): the store uses collection metadata (client 1.16) and
  Qdrant's BM25 text queries (client 1.20). With an older client `QdrantStore` now refuses to start and names the
  version it needs, instead of failing at the first collection with "Unknown arguments: ['metadata']" and blaming the
  server.
- `QdrantStore` no longer prints the Qdrant client's "Failed to obtain server version" warning over gRPC; the store
  checks the server version itself.
- `rich>=13` instead of `rich>=15`, so Orqestra installs next to Apache Airflow 2.10 (which needs `rich<14`). The
  whole test suite passes on rich 13.0.0 and 13.9.4.

## [0.1.0] - not yet published

The first release. Everything below is new in it.

### Added
- Prices from LiteLLM's community price list (MIT licence; the data file only, not the `litellm` package). A filtered
  snapshot ships with Orqestra (861 chat models from 13 providers, upstream commit `c5c31c5`, 2026-12-20) and works
  offline. The order is: your own price, the provider's live list, LiteLLM, then `models.json`. Every cost now carries
  `usage.price_source` and `usage.price_checked_on`. `oq.catalog.update_prices()` downloads a newer copy on request,
  `oq.catalog.set_price_sources(...)` changes the order, `scripts/litellm_prices.py` syncs and compares, and a weekly
  workflow (`.github/workflows/prices.yml`) opens a pull request when prices change. `price_for` now follows the same
  order as calls.
- Exact costs, or none. Costs the provider reports (OpenRouter `usage.cost`, xAI `usage.cost_in_usd_ticks`) are used
  as they are (`price_source="provider"`). Prices now carry service tiers, audio, reasoning, one-hour and extended
  cache writes, explicit-cache reads and charges Orqestra cannot count (`Price.service_tiers`, `audio_input`,
  `audio_output`, `cached_audio_input`, `reasoning_output`, `cache_write_1h`, `cache_write_extended`,
  `cached_input_explicit`, `unpriced_units`), all read from every LiteLLM cost field. A cost that cannot be computed
  exactly is `None` with the reason in the new `usage.price_note`; a cost that may be too high says "upper bound".
  `Price.breakdown()` returns both. Gemini's audio tokens are counted apart from text. Budgets reserve a call at the
  price of the service tier it asks for.
- An install extra for every working provider (`anthropic`, `deepseek`, `fireworks`, `gemini`, `mistral`, `moonshot`,
  `openrouter`, `qwen`, `xai`, joining `openai`, `groq`, `together`, `ollama`). They install nothing: every provider
  already works with the plain install.
- Install names reserved for planned vector stores (`pgvector`, `qdrant`, `chroma`, `pinecone`, `weaviate`, `milvus`,
  `lancedb`, `faiss`, `elasticsearch`, `opensearch`, `mongodb`, `azure-search`, `turbopuffer`, `vespa`). No vector
  store exists yet, so they install and enable nothing until each store is built.
- Release workflow (`.github/workflows/release.yml`): PyPI Trusted Publishing, TestPyPI on a manual run, PyPI on a
  GitHub release, with the tests, a tag/version check and a clean-install check first. Steps in `docs/releasing.md`.
- The local trace UI: `orqestra ui [--db FILE] [--port 7860]` (also `orqestra.ui.TraceServer` for notebooks and
  tests). Projects, a searchable and filterable trace list, the span tree with a waterfall, each model call's full
  messages, offered tools and reply, routing reasons, retries and fallbacks, approvals, handoffs and guardrails drawn
  as spans, sessions shown as conversations, cost and usage per model, tool and agent, scores added from the page, and
  live updates while runs happen. Standard library only, offline, listens on 127.0.0.1, refuses unknown hosts
  (DNS rebinding) and writes from other origins, and sends a strict Content-Security-Policy.
  The page has a projects overview, metric cards, a status filter (running, ok, error, waiting), a trace drawer with
  tree, timeline and agent-graph views, kind filters, keyboard navigation, span deep links, a formatted or JSON view,
  and light and dark themes.
- Live traces: a tracer also writes each span when it opens (status `running`) to sinks that declare
  `accepts_updates` (`SQLiteTraceStore` does), and replaces it when it ends. A trace shows in the UI as soon as its
  run starts, and its running spans grow until they finish. Sinks without `accepts_updates` (OTLP) still receive each
  span once, finished.
- Tracing captures content: `trace(..., capture="full")` (the default) keeps every model call's messages, tools,
  settings and reply (redacted, capped); `capture="metadata"` keeps no prompts, replies or tool payloads. New opt-in
  event `LLMContent` (`llm.content`), emitted only when a subscriber asks for it.
- `trace(..., project=, environment=, tags=, description=)` labels spans. `SQLiteTraceStore` gains `projects()`,
  `sessions()`, `usage()`, `summary()`, `version()`, `add_score()` and `scores()`, and `traces()` filters by project,
  session, status and text. Stores from earlier versions are upgraded in place.
- `apps/market_entry`: Market Entry Desk, a multi-agent application (eight agents on three providers, live web
  search, Our World in Data indicators, a Docker sandbox, a durable publish approval, a contact-redaction guardrail
  and number checks), traced into the trace UI, with offline end-to-end tests.
- Both apps trace to the store every Orqestra app shares (`telemetry.sqlite_path`, normally `~/.orqestra/orqestra.db`)
  under their own project (`insight-desk`, `market-entry-desk`), so one `orqestra ui` shows them side by side.
  `DeskConfig(traces=...)` chooses another file.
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
- **Hardening before 0.1.0.**
  - **Layer rule enforced.** `scripts/check_layers.py` runs in CI. It fails when a package imports a layer above it,
    imports the `orqestra` facade, or imports a planned package.
  - **Planned modules fail clearly.** Importing `orqestra.rag`, `orqestra.flows`, `orqestra.memory` and the other
    placeholders raises `ModuleNotBuiltError`, which is also an `ImportError` and a `FeatureNotBuiltError`, and names
    the ROADMAP stage. A test fails if any module is silently empty.
  - **Budget and idempotency stores never block the event loop.** The store protocols stay synchronous and
    thread-safe. Async code now calls a store that does I/O (SQLite, later Redis or Postgres) in a worker thread, via
    the new `RunContext.areserve`, `areserve_spend`, `arecord_usage`, `arecord_spend`, `acheck`, `acount_tool_call`,
    `BudgetHold.asettle` and `BudgetHold.arelease`.
  - **Safer defaults.**
    - The first side-effecting tool that runs on the *default* in-memory idempotency store logs one warning per
      process. Pass `InMemoryIdempotencyStore()` explicitly to accept the risk.
    - Tracing keeps prompts and replies only in development with local sinks. `capture` now defaults to
      `"metadata"` for other environments and for remote OTLP backends.
  - **Smaller public surface.**
    - Error classes went from 129 to 91. Alias names (`APIError`, `BadRequestError`, `Denied`, `Fatal`,
      `MaxStepsError`, `ContextLengthExceededError`...) are gone, as are errors and protocols for unbuilt features
      (ingestion, flows, retrieval, vector stores, reranking...).
    - `orqestra.llm` exports only `LLM`, `Model`, `ChatStream` and `SyncChatStream`.
    - An old name raises an `AttributeError` that says what to use.
- The README is rewritten as the PyPI page: what Orqestra is, a table of what is built and what is planned, install,
  and a 23-step guide from the first call to durable runs, traces and testing, followed by the designed (not built)
  parts, each marked as planned. Its links are absolute, so they work on PyPI.
- **HTTP library: `httpx` -> `httpx2`** (2.18.2), the fork of `httpx` 0.28.1 maintained by Pydantic, which current
  OpenAI and Anthropic SDKs also require. Its only breaking change is the package name. Orqestra's structure and public
  API are unchanged, with one exception: a custom `transport=` (used in tests) must now be an `httpx2` transport, such
  as `httpx2.MockTransport`, because `httpx2` refuses objects from `httpx`. `respx` patches only `httpx`, so it no longer
  intercepts Orqestra's requests: use `httpx2.MockTransport`. `SSL_CERT_FILE` and `SSL_CERT_DIR` are now read by
  Orqestra itself, so they mean the same thing whatever the library's defaults are.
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
- Costs that were too low or wrong: calls on priority, flex or batch tiers were priced at the standard rate, audio
  tokens at the text rate, one-hour cache writes at the five-minute rate, and cache writes with no known rate at the
  input rate. A long-prompt step LiteLLM described only partly was dropped, pricing long prompts at the short-prompt
  rate. Each of these now gives the right rate, or no cost with the reason.
- Five wrong prices in `models.json`, found by comparing with LiteLLM and confirmed on the official pages on 2026-12-19:
  OpenAI `gpt-5.6-sol` ($5 / $30, not $4 / $20), Groq `openai/gpt-oss-120b` ($0.33 / $0.71), `openai/gpt-oss-20b` and
  `openai/gpt-oss-safeguard-20b` ($0.17 / $0.36), and Together `zai-org/GLM-5.3` ($1.26 / $3.96, from Together's API).
- CI: types and tests now install every extra (`uv sync --locked --all-extras`), so the Redis, Postgres and Hugging
  Face modules type-check there as they do locally; `pythonpath = ["."]` lets `uv run pytest` import the shared test
  helpers; the path-escape test accepts Linux's answer for a Windows drive path. Reproduced on Ubuntu (WSL) with the
  locked packages: lint, strict types, export check, 2953 tests and the clean wheel install all pass.
- Traces lost a fallback: both attempts of one request shared a span, so the failed attempt and its error vanished.
  Each attempt now has its own model-call span (the failed one marked as an error, the next with `attempt`), and the
  routing decision, which comes before the call starts, is no longer dropped.
- A paid tool's cost (`ToolOutput.cost_usd`, such as a Tavily search) is on its span and in the trace total (new
  optional `ToolCompleted.cost_usd`); a failed model call no longer counts as "unpriced".
- Tool arguments (code a model wrote, long queries) are kept whole with `capture="full"` instead of being cut at the
  short attribute limit.
- The wheel left out `orqestra.observability` (imported by `import orqestra`) and `orqestra.cli` (the `orqestra`
  command); both are now packaged, and only the empty placeholder files stay out.
- An approval's decision (`approved`, `modified`...) and a routing decision's reason were dropped from span events.
- Model-call spans stored the message count under `messages`; it is now `message_count` (and `tool_count`), so the
  full messages can live under `messages`.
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
