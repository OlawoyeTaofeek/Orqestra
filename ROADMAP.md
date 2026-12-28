# Orqestra Roadmap

Orqestra is a provider-agnostic AI SDK and platform: LLMs, tools, agents, flows, RAG, guardrails, tracing, and a cloud to build, evaluate, fine-tune, host and deploy AI applications.

**How to read this file**

- Stages run in order. A stage starts only when the previous stage's **exit gate** passes.
- `[x]` done, `[~]` built but needs live verification, `[ ]` not started.
- Lower layers never import higher ones: `core <- llm <- tools <- agents / flows / runtime <- sandbox, browser, rag, cloud, ui`.
- Every stage ships with unit tests, mocked-HTTP tests where a network is involved, and a short live script the owner runs with real keys.
- Every call is traceable: cost, model, the reason it was chosen, attempts, failures.
- **Document set** (read in this order): `SCOPE.md` (the big picture, status and build order) · `ROADMAP.md` (what and when) · `TOOLKIT_USAGE.md` (toolkit and Agent signature, naming) · `HARNESS_USAGE.md` (deep-agent harness) · `TRACING_USAGE.md` (client, traces, local and cloud, how to use) · `TRACING_REFERENCE.md` (every type, argument, store schema, wire format) · `CLOUD_ARCHITECTURE.md` (cloud design) · `FRAMEWORK_INTEGRATIONS.md` (observe and deploy agents built with other frameworks, later layer) · `HARDENING.md` (what must be tested before each gate). Where two files disagree, `ROADMAP.md` wins and the other file gets fixed.
- Adoption rules for Africa (low bandwidth, local currency, local languages, data protection, mobile channels) are in the section "Built for Africa, usable worldwide" near the end and apply to every stage.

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

- [~] **Qwen / DashScope**: built (`qwen:` and `dashscope:`, regions intl, us, cn, hk, key `DASHSCOPE_API_KEY`, catalog of 38 models from the Qwen Cloud price page, Singapore prices); needs a live check; still to add: Omni models (priced by modality), context windows and ability flags (not on the price page), thinking mode (`enable_thinking`) tested live
- [ ] **Azure OpenAI** (deployments, `api_version`, key or Entra auth)
- [~] **OpenRouter**: verify live (model ids, provider routing options, usage and cost fields)
- [~] **Hugging Face** (Inference Providers, `router.huggingface.co/v1`, which is Hugging Face's own API): built: model-name policies (`:fastest`, `:cheapest`, `:preferred`, `:<provider>`), live model list with per-backend price, context length and tool support (`await provider.refresh_prices()`), cost by policy; needs a live check; still to add: the Hub adapter for embeddings, images, speech and video (Stage 1.6), dedicated Inference Endpoints (own URL, works today through `base_url`), HF-specific reasoning effort values, using the list's tool and structured-output flags for local capability checks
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
- [x] One conformance suite (`tests/conformance`) run against every provider's mocked transport: text, streaming, tools, images, errors, usage **Built (2026-12-17): 401 tests over 16 providers, including the tool loop; a newly registered provider fails the suite until it has a `Case`. It found that a cut-off stream on every OpenAI-style provider looked like a complete answer; fixed.**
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


### 1.6 Other model kinds (embeddings, images, speech, video, rerank)

The catalog already names the kinds (`chat`, `image`, `video`, `tts`, `stt`, `embedding`, `rerank`, `moderation`, `realtime`), and `core/protocols.py` already has `EmbeddingProvider` and `Reranker`. Nothing yet calls the other kinds. One rule for all of them: **a provider implements only the protocols it really has**, the same way `EmbeddingProvider` is separate from `Provider` today, and asking a provider for a kind it lacks raises a clear `UnsupportedFeatureError` before any network call.

- [~] **Protocols (additive, in `core/protocols.py`)**: `ImageProvider` (`generate_image`), `VideoProvider` (`generate_video`), `SpeechProvider` (`speak`, text to audio), `TranscriptionProvider` (`transcribe`, audio to text), next to the existing `EmbeddingProvider` and `Reranker`; typed request and response models (prompt, size or duration, seed; bytes plus media type, never a PIL or other library object in the public API); cost, latency and the request id recorded the same way as for chat **Built (2026-10-28): `ImageProvider`, `VideoProvider`, `SpeechProvider`, `TranscriptionProvider` and the request and response types in `core/media.py`; media comes back as bytes plus a media type; cost is `None` when unknown. Budgets, events and trace spans for these calls are not connected yet (Stage 5).**
- [~] **Entry points (names not final)**: `oq.embed("huggingface:BAAI/bge-m3")` (shared with Stage 6.2), `oq.image("huggingface:black-forest-labs/FLUX.1-dev")`, `oq.speak(...)`, `oq.transcribe(...)`, `oq.video(...)`, each with an `a` async twin, taking the same `provider:model` strings, `llm.yml` entries, keys and budgets as chat; results are saved to files or returned as bytes, and appear in the trace as spans of their own kind (`embedding`, `image`, `tts`, `stt`) **Built (2026-10-28): `oq.embed(model)`, `oq.image(model)`, `oq.video(model)`, `oq.speak(model)`, `oq.transcribe(model)` return small objects (`Embedder`, `ImageGenerator`, ...) with `ainvoke` and `invoke`; `oq.register_media_provider(...)` adds providers; embeddings also work on OpenAI, Together, Mistral, Fireworks, Qwen and Ollama through `POST /embeddings` (opt-in per provider, others refuse before the network).**
- [~] **Hugging Face Hub provider (optional extra `orqestra[huggingface]`)**: built on Hugging Face's own `AsyncInferenceClient` from `huggingface_hub` (provider `"auto"`, or one named backend), one adapter for every task the Hub serves: feature extraction (embeddings), text to image, text to video, speech to text, text to speech, reranking where offered. It sits next to the chat provider, which stays plain HTTP with no extra dependency. Chat keeps going through `huggingface:` on `router.huggingface.co/v1`; the Hub adapter is used for the other kinds. Method names and task support are checked against the installed `huggingface_hub` version when built, and a task the client lacks raises a clear error **Built (2026-10-28): `HuggingFaceHub` on `AsyncInferenceClient` (method names checked against huggingface_hub 2.3): embeddings, text to image (PNG bytes), text to video, text to speech, speech to text; `:backend` suffix selects the backend; tested on a fake client; needs a live check.**
- [ ] **Pricing for non-chat kinds**: per image, per second of audio or video, per million input tokens for embeddings; `Price` gets optional per-unit fields (additive, existing prices unchanged); a kind with no known price shows its cost as unknown, never zero
- [ ] **Other providers' media models**: OpenAI (images, TTS, transcription, embeddings), Gemini (images, embeddings), Together, Fireworks and Qwen (images, embeddings) through the same protocols, added one at a time after the Hugging Face adapter proves the shape
- [~] **Live check**: `scripts/live_check.py` gains a `--kind` option (embedding, image, tts, stt) that makes one small call per kind and reports PASS, SKIP (provider lacks it) or FAIL **Built (2026-10-28): `python scripts/live_check.py --kind embedding|image|video|tts|stt <model>`.**
- [~] Tests on a mock `AsyncInferenceClient` (no network): the embedding vector order and dimensions, an image saved with the right media type, a missing task, an unpriced call, a budget stop **Built (2026-10-28): 11 tests in `tests/unit/llm/providers/test_media.py`.**

**Exit gate:** with the owner's Hugging Face token, one embedding call, one image and one transcription succeed and appear in the trace with their kind and cost (or "unknown cost"); the same `oq.embed(...)` call works with OpenAI and with Hugging Face by changing only the model string; a provider without a kind refuses it before the network.


### 1.7 Live catalog layers (prices and limits without hand-kept files)

A shipped `models.json` goes stale, and OpenAI, Anthropic and Gemini publish no prices in an API. So the order of truth for a price is: **your override, then the provider's live list, then the shipped `models.json`**, and a price that is not known shows as unknown, never zero.

- [~] **Live refresh (built 2026-10-28)**: `await provider.refresh_prices()` and `await llm.arefresh_prices()` (sync twin `llm.refresh_prices()`); `alist_models()` on every OpenAI-style provider (object or bare-array lists); parsers for Hugging Face (per-backend price, policy suffixes), **Together** (type, context length, price per million tokens; image and audio kept unpriced) and **OpenRouter** (dollars per token converted to per million, `-1` kept as unknown, `links.next` pages followed); a failed refresh is reported and the shipped catalog stays in charge. Needs a live check; Together's price unit is not stated in its API reference (its catalog page says per million tokens), so the first live run must confirm it.
- [~] **Hugging Face config (built 2026-10-28)**: `llm.yml` `providers: huggingface:` with `api_key`, `timeout`, `options: {provider, bill_to}`, read by the Hub adapter (`HuggingFaceHub.from_settings`); constants in `huggingface/config.py`; `providers: qwen: {region: ...}` now reaches the Qwen provider; example block in `llm.example.yml`.
- [ ] **Orqestra catalog feed**: we publish one verified catalog file on a schedule; `orq catalog update` (and an opt-in `oq.update_catalog()`) fetches it, checks its signature and version, and keeps it beside the shipped file, so new models and prices arrive without an SDK release
- [ ] **Staleness warning**: an entry whose `verified_on` is older than a set age logs one warning per run; never blocks a call
- [ ] **Gemini and others**: read context and output limits from each provider's own model endpoint where it has one
- [ ] **OpenAI-style media endpoints**: images (`/images/generations`), speech (`/audio/speech`) and transcription (`/audio/transcriptions`) behind the existing `oq.image`, `oq.speak` and `oq.transcribe` entry points for OpenAI and Together; needs a multipart upload and a binary response in the HTTP layer
- [ ] **Drift check (test tooling only, not shipped)**: a script that compares our `models.json` prices with a public third-party list and flags differences for a person to review; never read at run time and never copied in

---

## Stage 2: Tool calling

- [x] `oq.run_tools(calls, tools, context=None)` (async twin `oq.arun_tools`): parallel execution, per-tool timeout, errors returned to the model, unknown-tool and bad-argument handling, `@oq.tool(parallel_safe=False)` per tool **Built (2026-12-17): `tools/loop.py`, on the existing `ToolExecutor`.**
- [~] Multi-step tool loop on `LLM` with `max_steps`, cost cap and loop detection **Built (2026-12-17): `oq.ToolLoop(llm, tools, max_steps=8, max_cost_usd=None, max_repeats=3, on_limit="raise" | "return")` with `run`, `arun`, `stream`, `astream`; new `LoopDetectedError`; a class in `tools/` and not a method on `LLM`, because `llm` may not import `tools`. `Agent` builds on it. Needs a live check.**
- [~] Streaming tool calls **Built (2026-12-17): `ToolLoop.stream` / `astream` give the model's stream events and a `ToolExecution` after each call. Needs a live check.**
- [ ] `oq.hosted.*` tool markers declared in `tools=[...]` next to normal tools
- [ ] Result size limits and untrusted-content tagging for tool output
- [ ] Example app: research assistant (Tavily search and extract tools, Markdown system prompt, SQLite history)
- [ ] End-to-end YAML app: tool loop + routing + fallback tested on Together, OpenAI, Qwen, Ollama, DeepSeek, Anthropic, Gemini

**Exit gate:** the research assistant runs on at least three providers with one YAML file; a failing tool does not crash the turn; parallel calls verified.

---

## Stage 2.5: Standard toolkit (`oq.toolkit`) and hosted tools

Ready-made tools any agent can switch on, built with the same rules as user tools: typed arguments and results, timeouts, result size caps, `side_effects` and `needs_approval` set correctly, untrusted-content tagging for anything fetched from outside, cost recorded, mocked tests.

Two flavours, both supported: **generic tools** (same interface on every backend, swap providers without changing code) and **service bundles** (everything one provider offers). Full usage examples: `TOOLKIT_USAGE.md`.

- [x] `oq.toolkit.web_search` (generic): one tool, pluggable backends (DuckDuckGo with no key, Tavily, Exa, Firecrawl, Brave, Serper or Google, SearXNG), chosen with `backend="..."`; typed `SearchHit` results (title, url, snippet, date, source); results usable as citations; used bare for defaults or called to configure (`web_search(backend="tavily", max_results=5)`) *Built 2026-12-18:* backends auto (first service with a key), tavily, exa, brave, firecrawl, searxng, duckduckgo or your own; typed `SearchHit`; untrusted; citations; paid searches reserved on the budget and charged at the reported price. Serper/Google not built (Brave covers an independent index). DuckDuckGo refuses automated readers on many networks.
- [x] `oq.toolkit.read_page` (generic): fetch a URL, clean to Markdown, PDF support (`allow_pdf`), `max_chars`, size cap, protection against calls to internal addresses (SSRF), robots rules, content tagged as untrusted; optional `backend="firecrawl"` (or Tavily extract) as the fetch engine for JavaScript-heavy pages *Built 2026-12-18:* Markdown from HTML, text, JSON, PDF (pypdf; `allow_pdf`); `max_chars` with reading in parts; `max_bytes`; public addresses only, every redirect rechecked; robots.txt; untrusted; `backend="firecrawl"` or `"tavily"`. Open: DNS-rebinding protection.
- [x] **Service bundles**, each exposing the whole service as separate tools sharing one key and one HTTP client: *Built 2026-12-18:* `tavily()` (search, extract, crawl, map), `exa()` (search, contents, answer; `findSimilar` is deprecated by Exa so not offered), `firecrawl()` (scrape, crawl, map, search, extract; extract via scrape with a JSON format since Firecrawl removed /extract on 2026-12-17). Mocked tests only: no Exa or Firecrawl key here; Tavily's search is live-checked, its extract/crawl/map are not.
  - `oq.toolkit.tavily()`: search, extract, crawl, map
  - `oq.toolkit.exa()`: search, contents, find_similar, answer
  - `oq.toolkit.firecrawl()`: scrape, crawl, map, search, extract
  - (capabilities checked against each service's current API when built; more bundles such as Brave, Serper or Jina Reader later)
- [x] Bundle controls: `only=[...]` picks capabilities, `approve=[...]` requires a person's approval per capability (the request shows the real arguments), `prefix=False` drops the provider prefix; tool names carry the provider prefix by default (`tavily_search`) so two bundles never clash *Built 2026-12-18:* `only`, `approve`, `prefix`.
- [x] A bundle can be passed straight into `tools=[...]` next to generic tools and the user's own tools *Built 2026-12-18:* a bundle is a `Toolbox`.
- [x] Credit-heavy capabilities (crawl, deep research) report their cost so it counts toward the run `Budget` *Built 2026-12-18:* reserved before sending, reported cost charged.
- [x] A name clash between two tools, or a missing key, fails when the agent is built, naming the tools or the variable *Built 2026-12-18:* checked in `Agent(...)`; missing keys fail when configured.
- [x] Bundle options also settable in `llm.yml` (`toolkit: tavily: {api_key, only, approve}`), with the same three ways of passing keys as the generic tools *Built 2026-12-18:* `toolkit:` section; keys only as `${VAR}`.
- [x] `oq.toolkit.wikipedia`: search and fetch a page, any language *Built 2026-12-18:* `oq.toolkit.wikipedia(language=...)`, search plus summaries; checked live in Swahili and Yoruba.
- [x] `oq.toolkit.arxiv`: search papers and fetch one paper's details; no API key; typed results (id, title, authors, year, abstract, url, pdf url); options `max_results`, `categories`, `sort_by` (relevance or date); the sync `arxiv` client runs off the event loop; respects arXiv's rate limit with a polite delay and a retry; a timeout or empty result is an error result the model can read, never a crash; results are marked untrusted; no side effects, so it belongs in `all_safe()` *Built 2026-12-18:* Atom API with the standard library (no `arxiv` package), typed `Paper`, `sort_by`, `categories`, one call every 3 seconds per process.
- [ ] Academic sources group (after `arxiv`, same typed `Paper` result so an agent treats them alike): Semantic Scholar, PubMed, Crossref; a de-duplication helper that merges the same paper by DOI or title across sources; an optional paper-to-full-text step through `read_page` or the Stage 6 PDF ingest
- [ ] `oq.toolkit.run_python`: runs code only inside a `Sandbox` (Stage 8); with no sandbox configured it refuses, it never executes on the host
- [~] `oq.toolkit.ask_user`: pauses the run and waits for a person's answer (built on interrupts, Stage 4) *Built 2026-12-18:* waits in-process for the terminal or an `ask=` channel. Open: pause and resume across restarts (Stage 4).
- [x] `oq.toolkit.finish`: ends a run with a typed result (`output_type`), for agents that must return a validated object *Built 2026-12-18:* `oq.toolkit.finish(output_type=...)` (an `ends_run` tool; a bad answer goes back to the model).
- [~] `oq.toolkit.transcribe`: speech to text through a provider audio model, local Whisper as an optional extra *Built 2026-12-18:* folder-confined audio through `oq.transcribe` (Whisper on Hugging Face by default). Open: local Whisper extra; not checked live.
- [x] Everyday tools: `current_time` (with timezone), safe `calculator` (no `eval`), `http_request` (host allow-list; approval for anything that is not a GET), folder-confined file tools (`read_file`, `write_file`, `edit_file`, `glob`, `grep`, `list_dir`; see the next item), JSON and CSV query helpers *Built 2026-12-18:* `current_time`, `calculator` (AST, no `eval`, limits on powers and factorials), `http_request(allow=[...])` (approval for anything but GET/HEAD), folder file tools. `json_query` and `csv_query` built too.
- [ ] **`bash` tool** (`oq.toolkit.bash(sandbox=...)`; details in `TOOLKIT_USAGE.md` section 8.1): `bash(command, cwd, timeout_s) -> BashResult` (`stdout`, `stderr`, `exit_code`, `timed_out`, `truncated`, `duration_ms`); needs a `Sandbox` (Stage 8 builds the Docker backend; until then the tool exists and refuses with a clear tool error); approval by permission rule, default ask; deny list for destructive patterns as a safety net, not the boundary; output head and tail kept, capped, marked untrusted; opt-in `oq.Sandbox.local(folder)` for local development (scrubbed environment, approval for every command, refused in production unless forced, PowerShell and POSIX shells reported to the model); background commands later
- [x] **Folder file tools** (`oq.toolkit.files(folder=..., mode="read" | "write")`, or each tool alone): `read_file(path, start=1, limit=200)` (large files in pieces), `write_file(path, content, overwrite=False)`, `edit_file(path, old, new)` (exact replace, fails unless `old` occurs exactly once, returns a short diff), `glob(pattern)`, `grep(pattern, path=".", ignore_case=False, max_results=100)` and `list_dir(path)`. They are thin wrappers over `oq.files.LocalFiles(folder)` and use the same names, arguments and results as the agent's virtual filesystem, so an agent moves between the in-memory backend, a real folder and the Stage 8 sandbox without a prompt change. Rules: confined to the folder (no `..`, no absolute paths, no symlink escape); read-only mode exposes only `read_file`, `glob`, `grep`, `list_dir`; `write_file` and `edit_file` have `side_effects=True` and honour path permission rules and approvals; binary and very large files are refused with a clear message; results are size-capped and marked untrusted; every call is traced with the path and byte counts, never the file content in `metadata` capture mode *Built 2026-12-18:* `files(folder=..., mode=...)` and each tool alone; paths resolved and confined; reading in pieces; no overwrite without `overwrite=True`; exact unique edits; Windows line endings handled.
- [ ] Planning and files from Stage 3 (`write_todos`, virtual filesystem) exported under the same namespace
- [~] **Hosted tools**: `oq.hosted.web_search()`, `code_execution()`, `file_search()` declared in `tools=[...]`; each adapter translates to the provider's own tool (OpenAI Responses, Anthropic server tools, Gemini Google Search grounding); where a provider has none, the call either fails with a clear error or falls back to the matching toolkit tool (`oq.hosted.web_search(fallback=oq.toolkit.web_search)`) *Built 2026-12-18:* `oq.hosted.web_search/code_execution/file_search` on OpenAI Responses, Anthropic and Gemini, `fallback` and `providers=`; live: OpenAI web search. Not live-checked: Anthropic (no working key), Gemini grounding (needs a paid plan), code execution and file search.
- [x] Hosted tool charges (per search) and the sources they return are recorded in `usage` and as `Citation` blocks *Built 2026-12-18:* counted per response and added to cost (OpenAI, Anthropic, Gemini search).
- [x] **Credentials for toolkit tools**: resolved in this order: argument, then the `llm.yml` settings, then the environment variable; held as secrets (never printed, logged or traced); a missing key fails when the agent is built, with a message naming the variable; per-user keys through a secrets resolver on the run context (shared with delegated auth, Stage 3) *Built 2026-12-18:* argument, then `llm.yml`, then environment; `PER_USER` with `RunContext(secrets=...)`.
- [x] `oq.toolkit.all_safe()` returns the set that needs no approval and has no side effects *Built 2026-12-18:* search (no key), read_page, wikipedia, arxiv, current_time, calculator.
- [ ] Conformance test: the same question answered with a hosted tool and with the toolkit tool, on each provider that supports hosted search
- [x] Agent result fields for tools and sources (names to confirm): `citations`, `output` (validated object from `finish`), `steps` (every tool call with arguments, result, duration, cost, attempts) *Built 2026-12-18:* `citations` (tools, sub-agents and provider citations), `output` (typed, also from `finish`), `steps`, `routing`, `attempts`, `reasoning`, `trace_id`.
- [x] Test helper: a fake search backend (`oq.toolkit.testing`) so agents using the toolkit are tested with no network and no key *Built 2026-12-18:* `oq.toolkit.testing.FakeSearch` and `offline(handler)`.
- [~] Mocked-transport tests for every backend and bundle (success, rate limit, bad key, timeout, oversized result); one live smoke script per service for the owner to run with real keys *Built 2026-12-18:* mocked-transport tests for every tool (success, refused key, private address, robots, size caps, bad input). Live: Wikipedia, arXiv, read_page, Tavily; DuckDuckGo refused.
- [~] `docs/toolkit.md` built from `TOOLKIT_USAGE.md`, one working example per tool and per bundle *Built 2026-12-18:* `docs/guides/toolkit.md`. Open: one example per bundle (no bundles yet).
- [~] **Core changes this stage needs** (all additive, new fields with defaults): charge tool spend to `Budget` (credits from a crawl or search count toward `max_cost_usd`); a secrets resolver on `RunContext`; cost and sources on tool results and tool events; a `toolkit:` section in the settings schema (plaintext keys in YAML stay refused; `${VAR}` references are the way, interpolation to confirm); one new error for duplicate tool names at build time (`MissingCredentialsError` is reused for missing keys); `oq.hosted.*` markers use the existing `ToolSpec` `builtin` type *Built 2026-12-18:* tool spend charged to the `Budget` (`reserve_spend`, `oq.tools.paid`), sources and cost on tool results (`ToolOutput`). Open: secrets resolver on `RunContext`.

**Exit gate:** a research agent answers a question with cited sources using `oq.toolkit.web_search` + `read_page` on three providers, and with `oq.hosted.web_search` on the providers that offer it; the same agent works with the Tavily, Exa and Firecrawl bundles; keys pass all three ways (argument, `llm.yml`, environment); an injected web page cannot trigger a tool call; a crawl's cost shows up in the run budget; `run_python` refuses without a sandbox.

---

## Hardening gate (before the Agent)

Written from a read-through of the retry, routing health, transport, events, hooks and executor code. Nothing here has been load tested. Full detail in `HARDENING.md`.

- [~] **Shared-state interfaces** in `core/protocols.py`, with in-memory defaults: `HealthStore`, `BudgetStore`, `IdempotencyStore`, `Checkpointer`, `Session` (conversation history, with a concurrency-safe write), `ConcurrencyLimiter` / `RateLimiter` for model calls. *Built 2026-12-18:* `BudgetStore` and `IdempotencyStore` (in memory and SQLite, used by `Budget` and `ToolExecutor`), `SessionStore` (version-checked `append`) and `Checkpointer` (in memory). *Open:* `HealthStore`, the limiters
- [ ] **Own-traffic rate and concurrency limits** (decided 2026-10-29): `RateLimiter` (requests and tokens per minute) and `ConcurrencyLimiter` (calls in flight), set per provider, per model and per run in `llm.yml` and in `oq.LLM(...)`; a call over the limit waits its turn (bounded by the deadline) instead of failing. Lives in the `LLM` call path once, so every provider, `embed`, `image`, `speak` and `transcribe` gets it with no per-provider code, and all existing calls work unchanged because the default is no limit. A provider's 429 and `Retry-After` also lower the limiter's pace for a while, so the limit adjusts to the real one. In-memory default now; the shared Redis one is Stage 10. Per-user and per-key limits arrive with the gateway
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

- [x] `oq.Agent` core loop: model call, tool calls, execute, append, repeat, on one shared `RunContext`; limits through `Budget` (`max_llm_calls` taken from `max_rounds`, and `max_cost_usd`); structured `output_type`
- [ ] **Slice 1b: minimal LangSmith exporter (pulled forward from Stage 5.1, right after slice 1)**: an `EventSink` that maps Orqestra events to LangSmith runs so an agent run is readable before our own trace UI exists; one Orqestra run is one LangSmith trace, with chain, llm and tool runs nested under it (agent name, model, tokens, cost, duration, retries and fallbacks, routing decision, handoff target); batched and isolated, so a slow or failing LangSmith never slows or fails a run; redaction applied before export; keys through the normal key rules (argument, `llm.yml`, environment); off by default and turned on by config. Stage 5.1 keeps its full scope and completes this exporter (feedback scores, prompt versions, dataset and experiment links), adds Langfuse and OTLP, and the Orqestra trace UI (Stage 9) still follows. Purpose: cost and latency can be compared against LangGraph and the OpenAI Agents SDK in one dashboard during the build
- [~] **`Session` protocol** in `core/protocols.py` (`get(session_id, limit)`, `add(session_id, messages)`, `clear`): holds conversation history, one record per conversation; the full record is stored and nothing is trimmed in storage; session ids are namespaced per tenant *Built 2026-12-18:* `SessionStore` with `load`, version-checked `append` and `clear`; reading only the last N messages is open.
- [~] Session backends under `oq.sessions.*`: memory, SQLite, Redis, Postgres, plus an encrypted wrapper; used as `Agent(session_store=...)` and `await agent(message, session="user-42")`; the `LLM` conversation helper uses the same store *Built 2026-12-18:* memory and `oq.stores.SQLiteSessionStore`; used as `Agent(session_store=...)` and `agent.run(..., session=...)`. *Also built 2026-12-18:* `PostgresSessionStore` and `RedisSessionStore` (with `ttl`), under `oq.stores`. Open: encrypted wrapper.
- [~] **History policy** (`oq.History`): token window, `keep_last`, summarise older turns, clear old tool results; runs as the `llm.before` hook and shapes only what the model sees; the trace records what was dropped or summarised *Built 2026-12-18:* `oq.History(max_turns, max_tokens, clear_tool_results_after)`, applied by the agent before the run. *Also built 2026-12-18:* `summarize=True` (running summary, `summary_model`). Open: recording what was dropped in the trace.
- [x] After any trimming `validate_conversation` runs, so a tool call is never separated from its result and the history stays valid for every provider *Built 2026-12-18:* trimming cuts at whole turns, so a call and its result stay together (tested).
- [x] Summaries are stored as their own record; the original messages stay in an archive *Built 2026-12-18:* a marked record in the session itself, so every store supports it; all messages are kept.
- [~] **Session production rules**: a version check or lock on write (two requests on one session cannot corrupt it); the write is part of the turn: retry on failure, alert if it still fails; idempotent saves (a retried request does not duplicate messages); retention (expiry time) and "delete this user's data"; optional redaction before storing; tenant isolation; a size limit per session *Built 2026-12-18:* version check, one run at a time per session in a process, and a clash across processes adds the later turn after the earlier one; a failed run stores nothing; input guardrails redact before storing. Open: retention, delete-user-data, size limit.
- [~] Session tests: concurrent writes to one session; trimming never splits a tool call from its result; summary round trip; delete-user-data; backend failure in the middle of a write *Built 2026-12-18:* concurrent writes in one process and across two store objects, trimming, restart. *Also built:* one contract suite for all four stores against real PostgreSQL and Redis, summary round trip. Open: delete-user-data.
- [~] Lifecycle hooks (before and after tool, before and after model, on stop) *Built 2026-12-18:* model and tool hooks exist; an on-stop hook does not.
- [x] Agents as tools, subagents with isolated context, handoff
- [~] **`Agent` signature** (every argument optional except the model): identity (`name`, `description`); model (`llm`, `reasoning`, `tool_choice`); instructions (`instructions` as text, a function of the run context, or a prompt reference; aliases `system` and `prompt=`; exactly one may be given); capabilities (`tools`, `mcp_servers`, `handoffs`); typed contract (`input_type`, `output_type`, renamed from `input` and `output` to avoid confusion with guardrails); safety (`input_guardrails`, `output_guardrails`); memory and durability (`session_store`, `history`, `checkpointer`); limits (`max_rounds`, `max_cost_usd`); `hooks` *Built 2026-12-18:* `name`, `description`, `instructions` (text or function), `tools` (MCP servers included), `handoffs`, `input_type`, `output_type`, `input_guardrails`, `output_guardrails`, `session_store`, `history`, `max_rounds`, `max_cost_usd`, `hooks`; `reasoning` and `tool_choice` go in `model_settings`. Open: `prompt=`, `system` alias.
- [x] **Reserved arguments fail loudly**: an argument whose feature is not built yet (for example `checkpointer=` before Stage 4) raises a clear "not implemented yet" error; nothing is accepted and silently ignored *Built 2026-12-18:* `checkpointer=` raises `FeatureNotBuiltError`.
- [~] **`mcp_servers=[...]`**: MCP servers are tool sources connected at run time (`async with agent:` or `await agent.connect()`, connecting automatically on the first call); per-server `only`, `approve`, timeout and circuit breaker; tool names prefixed by server; a name clash with another tool is caught when the server connects; a server that dies mid-run becomes an error result, not a crash *Built 2026-12-18:* MCP servers are tool sources given in `tools=[...]` (`oq.mcp.stdio`, `oq.mcp.http`), connected on first use, closed by `agent.close()` or `async with agent:`; `only`, `exclude`, `approve`, `prefix`, timeout; name clashes caught at start; a server dying mid-call is an error result, or outcome unknown for a side-effecting tool. Open: `mcp_servers=` alias, circuit breaker.
- [~] **Agent guardrail rules**: input guardrails run on the first agent of a chain, output guardrails on the last, and an agent in a handoff chain may set its own; input guardrails run alongside the model call where possible, output guardrails after the answer; a failed check raises `GuardrailTripped` carrying the guard and the reason; the run stops and the trace records it *Built 2026-12-18:* input guardrails of the first agent run before any model call; output guardrails of the first and the last agent run on the answer; a block raises `GuardrailViolationError` and emits `GuardrailTriggered`. Open: running input guardrails alongside the model call.
- [x] **Instructions as a function**: `instructions=lambda ctx: ...` builds text from the run context (date, user, tenant); `prompt=oq.prompt(name, label=..., variables=...)` loads a versioned prompt (Stage 5.3) *Built 2026-12-18:* sync or async, with or without the run context. `prompt=` waits for Stage 5.3.
- [x] **`agent.as_tool()`**: the caller keeps control; the sub-agent runs in an isolated context and its typed output comes back as the tool result *Built 2026-12-18:* isolated conversation, shared budget, deadline and `deps`, typed output as JSON, cost counted in the caller's result.
- [x] **`ToolSource` protocol** in `core/protocols.py`: any object that can turn itself into tools (agent, retriever, RAG pipeline, service bundle); `tools=[...]` accepts tools and tool sources alike *Built 2026-12-18:* `ToolSource.get_tools()`; MCP servers implement it, and an `Agent` in `tools=[...]` becomes a tool.
- [x] **Typed handoffs**: a handoff carries a Pydantic model (`Handoff[T]`), validated when Agent A passes it and again when Agent B receives it; a bad payload is an error with a clear message, not free text; the payload is recorded in the trace *Built 2026-12-18:* `oq.handoff(agent, input_type=...)` or the target's `input_type`; a bad payload goes back to the model as an error.
- [ ] **Delegated auth**: tools receive a scoped credential through the run context (a token vault); the model never sees the raw token; tokens are redacted from every event and trace
- [~] **Handoff details**: each target is shown to the model as a tool `handoff_to_<name>` built from the target's input type and carrying the target's `description`; `oq.handoff(agent, description=..., history="none" | "summary" | "full")` overrides per handoff (default: only the typed payload is passed, not the whole history); one shared run context (budget, deadline, cancellation); `HandoffStarted` and `HandoffCompleted` events with the payload; a checkpoint at every handoff *Built 2026-12-18:* each target is a tool `transfer_to_<name>` (the name models are trained on) with the target's `description`; `history="full" | "none"`; `HandoffOccurred` event. Open: `history="summary"`, a checkpoint at each handoff.
- [~] **Return handoffs (hub and spoke)**: a specialist may hand back to the triage agent (triage to specialist to triage is a normal trip and is allowed); `handoffs` stays a plain list that can be appended to after creation (`faq.handoffs.append(triage)`), because two agents that point at each other cannot be built in one expression; an optional shorthand such as `return_to=triage` (name to confirm); `oq.handoff(triage, description="...")` says when to return; on the next user message of a session the run starts at a chosen agent: `resume_at="entry"` (default, the triage agent) or `"last"` (the agent that spoke last, as the OpenAI Agents SDK does) *Built 2026-12-18:* return trips work (`faq.handoffs.append(triage)`). Open: `resume_at`.
- [~] **Typed run state (`deps`)**: an optional, typed object of the application's own state (for example `AirlineState` with passenger name, confirmation number, seat) carried on the `RunContext` and shared by every agent and tool in the run, including across handoffs; `oq.Agent[AirlineState](...)` is generic over it and `await agent(message, deps=AirlineState())` passes it in; tools read and update it through their tool context; it is never sent to the model unless a tool or instruction puts a value in text; it is saved at every checkpoint and restored on resume; redacted in events and traces by default; separate from `RunContext.attributes` (labels stamped on events); optional with `None` as the default, so nothing existing changes *Built 2026-12-18:* `deps=` on a run, `ctx.deps` in tools and instructions, never sent to the model or put in events. *Also built 2026-12-18:* `deps_type=` (checked at run start and at each handoff), `Agent[OutputT, DepsT]`, `ToolContext[Deps]`. Open: checkpointing.
- [ ] **Caller identity (read-only)**: a frozen, validated object set by the application when the run starts (`user_id`, `tenant_id`, `roles`, `locale`, `plan`), carried on the `RunContext` as `ctx.caller` and never settable by the model or by a tool; separate from `deps` (state that changes during the run); it is what tenant filters, session namespacing, per-user budgets, per-user secrets lookup, approval rules and audit records read, so those no longer depend on each tool remembering to check; included in every event and trace (ids only, no personal data beyond what the application chooses); optional with `None` as the default
- [ ] **Traced, safe state changes**: every change to `deps` is recorded as a `StateUpdated` event (field, old value, new value, which tool or agent, redacted by default), so a run's state history can be read in the trace, diffed between checkpoints and replayed; `deps` must be a Pydantic model and assignments are validated, so a tool cannot store a wrongly typed value; tools that run in parallel in one step have their changes applied in call order after the step, and two tools writing the same field in one step is flagged in the trace; optional per-field merge rules (for example append to a list) may follow later (name to confirm)
- [~] **Core changes for the two items above** (all additive): optional `caller` and `deps` parameters on `RunContext` (and passed to `child()`); a `StateUpdated` event in `core/events.py`; checkpoint serialization of `deps`; `LLM` and `ToolExecutor` keep working with neither set *Built 2026-12-18:* `deps` on `RunContext` (passed to `child()`); `caller` is open.
- [x] **Handoff guards**: `max_handoffs`; repeat limit (the same agent entered more than a set number of times in one request, default 3, stops A to B to A to B to A ping-pong without banning a normal return trip); a handoff to an agent not listed in `handoffs=[...]` is refused; an invalid payload goes back to the calling agent as an error to fix; build time: a warning for a handoff target without a description, an error for two targets with the same name *Built 2026-12-18:* `max_handoffs` and `max_visits` raise `HandoffError` with the path; duplicate handoff names fail when the agent is built.
- [~] **`AgentResult`** (what `agent.run(...)` returns): `text`, `output` (typed by the last agent that ran), `path` (names of the agents that ran, in order), `steps` (one entry per model call or tool call: name, arguments, result, duration, cost, attempts), `cost_usd` (models plus billed tools), `usage` (tokens including reasoning tokens), `routing`, `attempts`, `reasoning` (readable when the provider exposes it; token counts only when it hides it), `citations`, `trace_id`, `to_dict()` and `to_json()`; a compact `repr` (status, rounds, duration, cost, model, one line per step); agent config is named once and never repeated per item; the raw provider data stays under `provider_data` so nothing is lost; secrets are redacted *Built 2026-12-18:* `output`, `text`, `messages`, `new_messages`, `steps`, `path`, `handoffs`, `stop_reason`, `usage`, `cost_usd`, `to_dict()`, `to_json()`, a compact `repr`. Open: `reasoning`, `citations`, `trace_id`, `routing`.
- [ ] **Tool guardrails**: `input_guardrails` and `output_guardrails` on a single tool (also applied to a whole `ToolSource` such as a bundle or MCP server); the input guard checks the arguments before the tool runs, the output guard checks the result before the model sees it; a guard can allow, block with a message the model can read and recover from, or redact; examples: refuse a refund above a limit, block a URL outside an allow-list, scan a fetched page for injected instructions, redact PII from a result; a blocked call is an error result, not a crash, and is recorded in the trace with the guard name and reason; guards run for MCP and hosted tools too; they are separate from approvals (approval asks a human, a guard decides by rule)
- [x] **Additive-only rule for all of the above**: existing public behaviour does not change; every new argument and field is optional with the current behaviour as its default; `LLM`, `ToolExecutor`, `@oq.tool` and `ChatResponse` keep working as they do today; the existing test suite passes unchanged at every slice; a change that would break a current signature needs the owner's approval first *Built 2026-12-18:* the whole suite passes; the one behaviour change (a wrong typed answer gets one more try in `ToolLoop`) is in the changelog.
- [~] **Interaction tests** for the combinations that can break: guardrails with handoffs, sessions with checkpoints, MCP with the build-time name check, the history policy with tool-call pairs, `as_tool()` inside a handoff chain, a reserved argument raising its error *Built 2026-12-18:* guardrails with sessions, handoffs with streaming, `as_tool` with budgets, MCP with name clashes, reserved argument. Open: sessions with checkpoints (Stage 4).
- [ ] **`agent.graph()`** (static): the agent's possible paths from its definition (handoffs including return trips, `as_tool` sub-agents, tools, MCP servers as one node each) as JSON and Mermaid; used by docs, review and the UI's Definition view (Stage 4.2 holds the shared graph type)
- [ ] Skills: reusable instruction packs loaded on demand. Design: a skill is a folder with `SKILL.md` (name, one-line description, when to use it, instructions) and optional files (templates, scripts, examples). Only the name and description sit in the prompt; the model loads the full text with a `load_skill(name)` tool when it decides it needs it (progressive disclosure), so ten skills cost ten lines, not ten pages. Loading is a traced event with the skill version. Skills come from a folder, a package or the cloud registry (`Agent(skills=[...])`, `oq.skills.from_dir(...)`). Scripts inside a skill run only in a `Sandbox`. Skill text is trusted only if it comes from a source you configured; a skill fetched from outside is tagged untrusted. Tests: a skill is not loaded until needed; a missing skill is a clear error; two skills with the same name fail at build time
- [x] Streaming events for the whole run *Built 2026-12-18:* `agent.stream` / `astream` yield text, tool executions and handoffs.
- [~] **Run API (`invoke` family)**, additive; `await agent(...)` keeps working and means the same as `ainvoke`: *Built 2026-12-18:* `run`, `arun`, `invoke`, `ainvoke`, `await agent(...)`, `stream`, `astream`, `batch`, `abatch`; options `session`, `deps`, `context`, `run_id`, `timeout`. Open: `config=oq.RunConfig(...)`, `caller`.
  - `agent.ainvoke(input, **run_options)` (async) and `agent.invoke(input, **run_options)` (sync), both returning `AgentResult`; `agent.run` / `agent.arun` stay as plain aliases
  - `agent.astream(input, mode="events" | "text", **run_options)` (async iterator) and `agent.stream(...)` (sync iterator): events for the whole run, or only text deltas
  - `agent.abatch(inputs, max_concurrency=5)` and `agent.batch(...)`: many inputs, each its own run, results in input order, a failed item returned as an error result (or raised with `return_exceptions=False`), one shared `Budget` optional
  - `input` is a string, a list of messages, a dict, or an instance of the agent's `input_type`
  - run options are keyword-only: `run_id`, `session`, `caller`/`user`, `context`, `budget`, `deadline`, `metadata`, `tags`; the same options can be bundled as `config=oq.RunConfig(...)`; per-call options replace the agent's defaults for that run only
  - the same names on `Flow` (`flow.ainvoke`, `flow.invoke`, `astream`, `stream`), on `LLM` (`llm.ainvoke` and `llm.invoke` are aliases of `achat` and `chat`, returning `ChatResponse`), on tools (`tool.ainvoke(args)`, `tool.invoke(args)`), and on retrievers and RAG pipelines
  - sync rules: `invoke`, `stream` and `batch` run on the shared background loop; calling them from inside a running event loop raises a clear error that says to use the `a` version; Ctrl-C cancels the run and its pending tool calls
  - control calls (`resume`, `decide`, `get_run`, `cancel`) are async; sync twins are an open question
- [ ] `Conversation` helper and `llm.chat(history, keep=True)`

### Deep-agent building blocks

- [ ] Planning tool (`write_todos`) and virtual filesystem tools, with state inside the checkpointed run state
- [ ] **Filesystem backends** behind one `FileBackend` interface: `memory` (default, lives in run state), `local(folder)` (confined to one folder, no `..`, no symlink escape), `database` (per-tenant, in Postgres or SQLite), `sandbox` (the files inside a `Sandbox`, Stage 8), and a `composite` that routes by path prefix (for example `/scratch/` in memory, `/memory/` in the database, `/work/` in the sandbox). Tools on top: `ls`, `read_file` (with line ranges), `write_file`, `edit_file` (exact replace, fails if not unique), `glob`, `grep`. Rules: every path is checked against the backend root; a write that would overwrite needs `overwrite=True` or an approval rule; file size and count caps; every file change is an event; files in run state survive a crash and a multi-day pause
- [ ] **Capability bundle**: tools + instructions + state fields + optional hooks, accepted by `Agent`
- [ ] `step.before` and `step.after` hook points (for example, stop after the same tool call repeats three times)
- [ ] Summarisation as a hook on `llm.before` (the simple form; the full policy is in "Context management" below)
- [ ] Approval requests show the real tool arguments as readable text; approval rules inspect arguments, not only tool names (needed for gateways with one generic `call` tool)
- [ ] Tool spend counts toward `Budget`; stop a run when a prepaid balance is low
- [ ] `oq.agents.deep(...)` preset built from the pieces above
- [ ] **One engine rule**: `oq.agents.deep(...)` returns an ordinary `oq.Agent`; it only switches on defaults (planning, in-memory files, subagents, offloading, compaction, cache-friendly layout). Any argument passed replaces that default. A plain `oq.Agent(...)` adds nothing extra. Result, tracing, approvals, budget and resume behave the same on both

### Harness parity (additions found by comparing with LangChain Deep Agents' `create_deep_agent`)

All are new optional arguments or new objects. None changes an existing signature or default.

- [ ] **File-based memory (`AGENTS.md` form)**: `Agent(memory_files=["/memory/AGENTS.md"])` loads those files from the file backend into the prompt at start (after the stable prefix, size-capped, marked as remembered notes and not as instructions). Sits beside the Stage 6.5 searchable memory store; both can be used together. The agent may update the file with `edit_file`, and writes to it can require approval
- [ ] **Path-based file permissions**: `Agent(file_permissions=[oq.FilePermission(path="/memory/**", ops=["write", "edit"], mode="interrupt"), oq.FilePermission(path="/secrets/**", ops=["read", "write"], mode="deny")])`; modes `allow`, `deny`, `interrupt` (waits for approval through the normal approvals lifecycle); rules are checked in order and the first match wins; no match means allow; enforced in the file tools and the sandbox file tools, not only in the prompt; subagents inherit the rules unless they set their own, which replace the parent's. Works together with `permission_mode` and argument-based approval rules
- [ ] **Background (async) subagents**: a subagent run as a separate durable run that the parent does not wait for. Tools given to the parent: `launch_task`, `check_task`, `update_task`, `cancel_task`, `list_tasks`. The subagent can be local (own run id, own checkpoint) or remote (a deployed Orqestra agent or an A2A agent, with URL and headers). Rules: the parent's budget and the child's budget are linked (`inherit_budget`), a child outlives a parent restart because it is its own run, results are delivered as an event and as a file, cancelling the parent cancels children unless `detached=True`, and a maximum number of live children applies. Uses run states from Stage 4 (`queued`, `running`, `waiting`)
- [ ] **Default general-purpose subagent**: with subagents on, a `general-purpose` subagent (same tools as the parent minus `task`, fresh context) is added unless `general_purpose_subagent=False`; with no subagents at all the `task` tool is not exposed
- [ ] **Subagent inheritance rules**, written down and tested: approvals, file permissions, guardrails, `Budget`, deadline, cancellation and tracing are inherited by a declarative subagent by default; a subagent may set its own approvals, permissions or guardrails, which replace the parent's for that subagent; a compiled or remote subagent does not inherit and is configured where it is built; the run context (tenant, user) is always inherited and cannot be overridden by the model
- [ ] **Subagent overrides**: a subagent spec may set its own `model`, `tools`, `instructions`, `skills`, `output`, `approvals`, `file_permissions`, `context`, and `hooks`
- [ ] **Response cache** (off by default): `LLM(cache=oq.ResponseCache(...))` and `Agent(cache=...)` store model responses for identical requests (exact match; semantic match as an option), with a TTL, per-tenant keys and a backend (memory, SQLite, Redis). Never caches a call that has tool calls with side effects, never shares across tenants, records `cache_hit` on the span and costs nothing on a hit. Separate from provider prompt caching in "Context management"
- [ ] **Harness profiles (per model family)**: `oq.Profile(match="anthropic:*", prompt_suffix="...", exclude_tools=[...], context=oq.Context(...), tool_result_limits=...)` applied automatically when the model matches, so one agent definition can carry model-specific tuning (a longer reminder for one family, a tool a model handles badly removed, different offload thresholds). Profiles are listed in the trace so it is clear what was applied. User arguments always win over a profile
- [ ] **Prompt assembly order, documented and tested**: caller `instructions`, then preset or profile base text, then profile suffix, then skill index, then memory block; a system prompt given as structured blocks keeps its `cache_control` markers; the final prompt can be printed with `agent.prompt_preview()` (no secrets) so no prompt is ever hidden
- [ ] **Middleware-style control over the stack**: the agent's built-in steps (skills, files, subagents, compaction, patching of dangling tool calls, caching, memory, approvals) run in a fixed documented order; user hooks can be inserted `before` or `after` a named step; a step can be turned off by name (`exclude=["compaction"]`) except the protected ones (files and subagents when their tools are on, and the tool-call/result pairing guard), which raise a clear error; excluding a name that does not exist is an error
- [ ] **Typed custom state**: `Agent(state=MyState)` where `MyState` is a Pydantic model or TypedDict extending the base run state (plan, files, pending approvals); extra fields are checkpointed, appear in `result.state`, and are passed to declarative subagents; extensions made through capability bundles stay scoped to the hooks and tools that use them
- [ ] **Layered skill sources, last one wins**: `skills=[oq.skills.from_package("org_skills"), oq.skills.from_dir("./team"), oq.skills.from_dir("./project")]`; a later source overrides an earlier skill of the same name (this is the one case where duplicate names are allowed, with a trace note showing which won); skills may also be read from the file backend path (`/skills/...`) so cloud users can upload them
- [ ] **Patch dangling tool calls**: before every model call, a tool call with no result (after a crash, a cancel, or a rejected approval) is given a synthetic result such as "cancelled" so providers never reject the history
- [ ] **`debug=True`**: prints each step, tool call, offload and compaction to the console and turns on full local tracing; never prints secrets
- [ ] **Execution without a sandbox**: `execute`/`bash` called with no sandbox returns a clear tool error to the model (not an exception and never a host run), matching `run_python`
- [ ] **Tests**: a subagent inherits and overrides approvals as specified; a path rule denies a write inside the sandbox files; a background child survives a parent restart and its result arrives once; a cache hit costs zero and is never used for a side-effecting call; two profiles match in order and user arguments win; excluding a protected step raises; the prompt preview matches what the provider received

### Context management (long-running agents)

Long agents fail when the context fills with old tool output. These pieces keep the window small, cheap and cache-friendly, and every one of them is traced so you can see what was dropped and why.

- [ ] **Context budget**: `Agent(context=oq.Context(max_tokens=..., reserve_for_output=...))`; token counts come from the provider's usage when known, from a local estimate otherwise; the current fill level is on every trace span, and a `ContextNearLimit` event fires at a set percentage (default 80%)
- [ ] **Offloading large tool results**: a result over a threshold (`offload_over_tokens`, default 4,000) is written to the filesystem backend (`/offload/<run>/<call-id>`) and the model sees a short preview, the size and the path, plus a note that it can `read_file` or `grep` the rest. Rules: the full result is kept exactly, never trimmed in the store; the preview is marked as a preview; untrusted tagging carries over to the file; a read of an offloaded file is counted in `Budget` like any tool call. Also applies to very large tool arguments in old turns (the model's own long file writes)
- [ ] **Clearing old tool results**: after N turns, a tool result that is offloaded or no longer needed is replaced by a one-line stub; the call and its stub stay paired so providers never see a tool call without a result; policy per tool (`context_keep="always" | "recent" | "stub"`)
- [ ] **Compaction (summarization)**, as a policy object: `oq.compaction.Summarize(model=<cheap model>, trigger=0.8, keep_last=6, keep=["system", "plan", "pending approvals"])`, plus `Truncate` and `SlidingWindow`; the summary must keep: the goal, decisions made, open tasks, file paths, ids and numbers the run still needs, and anything a person approved or rejected. Rules: the full original history is saved to a file before it is replaced (`/history/<run>/<n>.md`) so nothing is lost and the agent can search it; compaction never splits a tool call from its result; compaction never removes the system prompt or a pending approval; the summary model's cost counts in `Budget`; the compaction is an event with tokens before and after. A compaction that fails keeps the old history and the run continues (fail safe), with a warning
- [ ] **Cache-friendly layout**: the prompt is built in a fixed order so the provider can cache the stable prefix: system prompt, tool definitions (sorted, stable), skill index, then memory, then conversation; nothing that changes every call (timestamps, random ids, counters) goes in the prefix; compaction and clearing happen in batches, not on every turn, so the prefix does not change each call. Provider mapping: Anthropic `cache_control` breakpoints (system, tools, and a rolling one on the last stable turn), OpenAI automatic prefix caching (keep the prefix identical), Gemini implicit and explicit caching. Cache read and write tokens are recorded separately and priced separately in `cost_usd`; the trace shows cache hit rate per run
- [ ] **Context-limit recovery**: a provider "context too long" error triggers compaction once and a retry, not a failed run
- [ ] **Subagent isolation as context control**: a subagent gets its own window and returns only its result (a typed value or a file path), so heavy reading never enters the parent's context; the parent's trace shows the subagent's token and cost totals
- [ ] **Memory in context**: long-term facts (Stage 6.5) are retrieved by relevance and added after the stable prefix, capped in size, and marked as remembered facts, not instructions
- [ ] **Tests (mock model)**: a 200-turn run stays under the budget; an offloaded result can be read back byte for byte; compaction keeps the goal, the plan and a pending approval; no tool call is left without its result after clearing; a crash between "save original" and "replace history" leaves a valid history; cache-prefix test: two consecutive calls share an identical prefix up to the last stable turn; the same run on three providers keeps the same facts after compaction

**Exit gate (context):** a research run that reads 40 large pages finishes under its token budget with offloading and compaction on; the final report still cites facts from early pages (found again through the saved files); the trace shows fill level, each offload, each compaction (before and after) and cache hit rate; the same run without these features is shown next to it for cost and quality.

**Exit gate:** the support-triage project (orders, FAQ, approval-gated refund) runs on the Agent with tests for refusal, approval and cost cap; a deep-agent run (plan, files, sub-agent, approval) works end to end on a mock model; a triage agent hands a typed case to a specialist, the payload is validated and traced, a handoff loop is stopped, and the same specialist works as `agent.as_tool()`; a conversation continues after a process restart through a session, and the history policy never leaves a tool call without its result; every `Agent` argument whose feature is not built yet raises a clear error instead of being ignored.

### 3.4 Skills ecosystem (build, share, install, trust)

Builds on the "Skills" design above. All additive. Goal: people can write skills and agents with Orqestra and share them the way open-source libraries are shared.

- [ ] **Skill format**: folder with `SKILL.md` (frontmatter: `name`, `description`, `version`, optional `requires_tools`, `requires_sandbox`, `license`, `author`, `tags`); optional `scripts/`, `templates/`, `examples/`, `tests/`. The frontmatter `name` and `description` follow the common SKILL.md convention so skills written for other tools can be read; unknown frontmatter fields are kept and ignored, never an error. Compatibility is checked against real third-party skills when we build it, not assumed
- [ ] **Skill pack**: a distributable bundle of skills and optional agent presets, with a manifest (`orqestra-skills.toml`): name, version, skills list, required Orqestra version, required toolkit tools; installable from a folder, a git URL, a package index, or the Orqestra registry
- [ ] **CLI**: `orq skills new <name>`, `orq skills validate <path>`, `orq skills test <path>`, `orq skills install <source> [--version X]`, `orq skills list`, `orq skills update`, `orq skills publish`
- [ ] **Versioning**: semantic versions; a lock file (`orqestra-skills.lock`) pins exact version and content hash; the trace records the skill name, version and hash on every load; updating never happens silently
- [ ] **Trust rules**: three levels: `trusted` (your own folder or a source you configured), `reviewed` (a pack signed by a publisher you allow), `untrusted` (anything else); an untrusted skill can add instructions only and cannot grant tools, approvals or sandbox scripts; install shows the skill's tool requirements and script list before anything is enabled; a skill never changes the approval rules or guardrails of the agent that loads it
- [ ] **Skill scanner** (at install and in CI): flags scripts that touch the network or secrets, instructions that try to override the system prompt or ask the model to hide actions, oversized skills, and requirements for tools the agent does not have; reports, does not auto-fix
- [ ] **Skill tests**: `tests/` inside a skill holds cases (input, expected behaviour) run on a mock or a real model; checks include "the skill is loaded when relevant", "the skill is not loaded when irrelevant", "the output follows the skill's checklist", and cost per case; a skill pack fails CI below a set pass rate; evals reuse Stage 7
- [ ] **Skill selection quality**: measure how often the model loads the right skill from the descriptions alone; descriptions are linted (clear trigger, under a length limit, not overlapping another skill's); a report lists skills that are never loaded
- [ ] **Registry** (with the cloud, Stage 10): publish, search, version list, download counts, publisher verification, yank a bad version; the open-source SDK works fully without it (folders and git only)
- [ ] **Agent presets as packs**: a pack can include an agent definition (instructions, skills, tools by name, approvals and permission defaults, limits) that loads with `oq.agents.from_pack("dev-assistant")`; tools a pack asks for are never granted automatically, the user's agent must supply or allow them
- [ ] **Starter packs** (written by us, our own text, nothing copied from other collections): a software-delivery pack as a worked example (planning, testing, debugging, security review, performance, code review, shipping), a research pack, a customer-support pack, an African-business pack (payments, mobile money, WhatsApp and USSD flows, local-language handling); the software-delivery pack needs Stage 8 (sandbox, bash, git tools with approval before push)
- [ ] **Tests**: install, pin, update and rollback; a pack with an unknown frontmatter field loads; a malicious sample skill is flagged by the scanner and cannot grant a tool when untrusted; two packs with the same skill name resolve by the declared order and the trace says which won; `orq skills test` fails when a skill is never loaded for its target prompts

**Exit gate:** a third-party-style pack is installed from a git URL, pinned, scanned and loaded by a `deep` agent; an untrusted pack cannot add a tool or change an approval rule; the software-delivery starter pack plans, edits, tests and reviews a small repo inside a sandbox and pauses for approval before a push.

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

**Approval lifecycle (pause for days, resume exactly):** what exists today in code is the `needs_approval` rule on a tool, the `ApprovalHandler` protocol, `ApprovalDecision` (`approved`, `rejected`, `modified` with changed arguments), the `ApprovalRequested` and `ApprovalResolved` events (including `expired`), fail-closed behaviour (no handler means denied, expiry means denied, a rejection comes back to the model as a readable error), and `ApprovalExpiredError`. The handler is still an in-process `await`, so a run does not survive a restart. The items below make it durable.

- [ ] **Run states**: `queued`, `running`, `waiting`, `completed`, `failed`, `cancelled`, `expired`; `waiting` carries a reason (approval, a person's answer through `ask_user`, an external event or webhook, a scheduled time) and the list of pending requests; the result of a run exposes `status` and `waiting_for`
- [ ] **`ApprovalStore` protocol** (`create`, `get`, `list_pending`, `decide`, `expire_due`) with memory, SQLite and Postgres backends; `decide` is a compare-and-set, so two approvers clicking at once produce one decision and the other gets a clear conflict; every record holds the run and thread id, the step, the tool name, the exact arguments and their hash, the reason, who may decide, `created_at`, `expires_at`, status (`pending`, `approved`, `rejected`, `modified`, `expired`, `cancelled`), and who decided, when and why
- [ ] **Decisions**: approve; approve with edited arguments (`modified`); reject with a reason (default: the model reads the reason and adapts, the run continues); reject and stop (the run ends as `cancelled` with the reason); edit the run state, then resume
- [ ] **Resume**: a worker, a CLI command or an API call (`agent.resume(run_id)`, name to confirm) loads the checkpoint and continues from the exact step; the approved call runs with exactly the approved arguments (the stored hash must match unless the decision was `modified`); the idempotency key is kept across the pause and the restart, so a tool that already ran is not run twice; a side-effecting call that was in flight at the crash is marked outcome-unknown and asked about, never silently repeated; the resumed run continues the same trace; `caller` and `deps` are restored from the checkpoint; secrets are looked up again on resume and are never stored in the checkpoint
- [ ] **Time while waiting**: waiting time does not count against the run's `timeout`; a separate `max_wait` per run and per approval applies; the budget already spent is kept; time comes from the injectable clock so tests can jump three days
- [ ] **Expiry policy** per tool or agent: `on_expire="reject"` (default, fail closed), `"cancel_run"` or `"escalate"` (notify the next approver); expiry is applied by a scheduled sweep and also checked when a decision arrives, so an approval after expiry is refused
- [ ] **Who may approve**: `approvers` rules (users or roles, optionally "not the requester" for four-eyes review, and amount-based tiers); the approver is authenticated by the application and their identity is recorded; a decision from an unauthorised person is refused and traced
- [ ] **Parallel approvals**: a step with several calls needing approval stores each request separately; calls that need none run at once and their results are saved; partial decisions are kept; the run resumes when all are resolved
- [ ] **Delivery and reminders**: a notification hook (email, Slack, WhatsApp, webhook) that carries a link and a readable summary of the real arguments; reminders and escalation after a set time; decisions are idempotent (a second click with the same answer is ignored, a conflicting answer is refused)
- [ ] **Cancel and limits**: cancelling a waiting run resolves its pending approvals as `cancelled`; a maximum number of pending approvals per run and per user
- [ ] **Version safety**: a stored run records the agent definition version (a hash of instructions, tools and handoffs); resuming with an incompatible definition is refused with a clear message, or migrated through a declared migration, never run half-wrong
- [ ] **Audit trail**: every request, decision, reminder, expiry and resume is an event with the approver, time, reason and the arguments (redacted for display, exact copy kept in the encrypted approval store); the approvals inbox (Stage 9) and the cloud (Stage 10) read from the same store
- [ ] Flows (4.2): the `human` node and `ask_user` use the same machinery

**Exit gate (approvals):** a refund over the limit pauses; the process is killed; three days later (fake clock) a manager approves with a lower amount; the run resumes at the exact step, the refund runs once with the edited amount, and the trace shows request, decision and resume; a rejection with a reason makes the model offer an alternative; an approval after expiry is refused; two simultaneous decisions leave one winner.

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
- [ ] **`Invokable` protocol** (name not final) in `core/protocols.py`: anything with `ainvoke`, `invoke`, `astream`, `stream` and `abatch` (bounded concurrency). `LLM`, tools, `Agent`, `Flow`, retrievers, RAG pipelines and chains already use these names; the protocol makes it a checked contract, so any of them can sit in a chain or a flow node. Generic in input and output (`Invokable[In, Out]`) so pyright flags `a >> b` when a's output cannot feed b's input. No dependency on LangChain; the names and shapes are our own
- [x] **Chains, built early on their own (December 2026)**: `orqestra.chains` has `template`, `placeholder`, `parse`, `fn`, `parallel`, `passthrough` and `step`, with invoke, batch and stream, run-context budgets and `chain.step` events. They live in `oq.chains`, not at the top level, because the facade is capped at 50 names. Not yet done from the item below: a chain as a `Flow`, `chain.to_flow()`, one span per step, and pyright catching a type mismatch between steps
- [ ] **Chains (`>>`)**: `oq.template("Summarise: {text}") >> llm >> oq.parse(Summary)` builds a `Chain` in one line; a chain is a `Flow` underneath, so it is traced, budgeted, retried and streamed like any flow, and `chain.to_flow()` turns it into a named flow when branches, loops or a human approval are needed later. Helpers (names not final): `oq.template` (inline template; `oq.prompt(name, label=...)` stays the versioned prompt of Stage 5.3, and a fetched prompt is also a template step), `oq.parse`, `oq.fn` (wrap a plain function), `oq.parallel(a, b)` (run side by side, merge into a dict). Uses `>>` and not `|` (bitwise-or breaks type checking and error messages). Test: a three-step chain gives the same result as the equivalent flow, produces one trace with one span per step, and a type mismatch between steps is caught by pyright
- [ ] **Graph events carry what a UI needs**: every node event has the flow and node id, the iteration number, the edge taken and the reason for a branch (the router's decision and its input); a loop records each pass as a separate node instance
- [ ] **Static graph export**: `flow.graph()` and `agent.graph()` return a serializable graph (JSON, plus Mermaid text for docs): for a flow, its nodes and edges; for an agent, its possible paths (agents reachable through `handoffs`, `as_tool` sub-agents, and tools, with MCP servers as one node each), so the possible paths can be seen before any run

**Exit gate:** a flow with a branch, a fan-out and a human approval pauses, survives a process restart, resumes, and replays from a chosen step.

**Exit gate (graphs):** a flow with a loop and a `map` node exports a graph; a run of it produces events from which the executed graph is rebuilt exactly (node, iteration, edge taken, branch reason); `agent.graph()` of the triage example lists every possible handoff path, including the return trip.

---

## Stage 5: Observe, guardrails, prompts

### 5.1 Tracing

- [ ] Span tree for every run (id, parent, kind, times, status, request, response, cost, tokens), built from lifecycle events
- [ ] **Spans carry graph information**: agent name, flow and node id, iteration number, the handoff target and payload, the router's decision, and parent links, so both the span tree and the graph views (Stage 9) can be rebuilt from stored events alone, with nothing guessed in the UI; the same fields are mapped into OTLP and LangSmith/Langfuse exports
- [~] Exporters: console, SQLite (default), OTLP, cloud **Console built (2026-12-18): `oq.observability.ConsoleView`, a live rich view on the event bus, plus the `Exporter` / `watch` seam the others will use. SQLite, OTLP and cloud not built.**
- [ ] **Third-party observability, the user's choice**: Orqestra traces can go to LangSmith, Langfuse, Arize Phoenix, Datadog, Grafana or any OpenTelemetry backend instead of (or as well as) Orqestra's own store. Config only, no code change: `observe: {exporters: [langfuse, orqestra]}`
- [ ] **Local-first tracing contract**: everything the Stage 9 trace page shows (the prototype's header, span tree, timeline, graph, Input/Output, Attributes, Routing, Events, Feedback, cost, tokens with cache split, retries and fallbacks, approval waits, redaction marks) is read from Orqestra's own span schema in the local SQLite store. It needs no OpenTelemetry, no OpenInference, no network and no account. Cloud adds storage, teams and analysis on the same schema, never extra data the local page could not show. Build order: span schema and SQLite store (Stage 5.1) with agent, model, tool, guardrail and handoff spans, then retriever spans (Stage 6), approval spans (Stage 4), then the Stage 9 page
- [ ] **`oq.Client` and `oq.Tracing`** (usage in `TRACING_USAGE.md`, full specification and build order in `TRACING_REFERENCE.md`: `Span`, `Trace`, `Score`, event-to-span builder, SQLite schema, cloud ingest format, 12 acceptance tests; steps 1 to 5 need only the existing `LLM` and events): one client for local and cloud (`oq.Client()` local, `oq.Client(api_key=...)` or `ORQESTRA_API_KEY` for cloud; `oq.Cloud()` kept as a shortcut), the same methods in both (`traces`, `scores`, `prompts`, `evals`, `approvals`), cloud-only methods raise `CloudRequired`; tracing configured by `oq.Tracing(exporters, capture, sample_rate, always_keep, redact, max_payload_chars)`, an `observe:` block in config and `ORQESTRA_*` variables with a fixed precedence; `client=` optional on `LLM` and `Agent`; `oq.RunConfig` (name, tags, metadata, session, user, capture) on LLM calls and agent runs; `client.trace` and `client.span` for custom code; exporters are event-bus subscribers (bounded queue, never raise, never slow a run, redaction before export, local store first); flush and shutdown behaviour; `oq.testing.capture_traces()`
- [ ] **Field coverage test**: a checklist generated from the trace page lists every field it displays; a test runs a mock agent and fails if any displayed field is missing from the stored spans (so the UI never guesses, and an export can never contain more than the local store)
- [ ] **OpenInference mapping (option on the OTLP exporter)**: `exporters: [otlp(attributes="openinference")]` writes spans with OpenInference attribute names so Arize and Phoenix draw their agent, tool and retriever views; our schema stays the source of truth and there is no dependency on the OpenInference package; attribute names are checked against the OpenInference spec when built; test: an exported trace loads in Phoenix with the span kinds and token counts intact
- [ ] OpenTelemetry exporter that maps spans to the OTel GenAI semantic conventions (model, tokens, cost, tool calls, finish reason, routing decision as attributes), so any OTLP-compatible platform can read them
- [ ] Native exporters for LangSmith and Langfuse where OTLP loses detail: feedback scores, prompt versions, dataset and experiment links, run tree shape
- [ ] The minimal LangSmith exporter is built earlier (Stage 3, slice 1b); this stage completes it and adds the other exporters
- [ ] Several exporters at once; each is isolated, so a slow or failing platform never slows or fails the run; redaction applies before anything leaves the process
- [ ] Optional import side: read traces from those platforms for evals (Stage 7)
- [ ] **Keep the door open for other frameworks**: the span builder and exporters use one attribute-name table in both directions (export mapping and the reverse for import), and `Span` gets the optional fields `source`, `framework`, `framework_version`, `fidelity`, `raw_kind` when the foreign layer starts (`FRAMEWORK_INTEGRATIONS.md`). No work now beyond not hard-coding names in two places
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
- [ ] **Custom guardrails are first-class** (today a custom guardrail is any object with a `name` and `async check(content, *, stage) -> GuardrailResult`, attached with `hooks.add_guardrail(...)`; a custom tool guard is any object with a `name` and `check(request) -> GuardDecision`; neither needs a base class). Additions, all optional and additive:
  - a `@oq.guardrail(stages=[...])` decorator that turns a plain function (sync or async, returning a verdict or a bool) into a guardrail
  - `oq.guards.llm_judge(llm, policy=...)`: a small model checks the content against a written policy; its cost counts toward the run budget, it is traced as its own span, it has a timeout, and `on_error="block" | "allow"` says what happens if the judge itself fails (default: block, fail closed)
  - composition: `all_of(...)`, `any_of(...)`, and `when(stage_or_tool, guard)` so one guard can be limited to some agents, tools or stages
  - registration by name (`oq.guards.register("redact_ng_ids", factory)`) so a guard can be named in `llm.yml` and shipped as a plugin package (entry point), which is how a shared set of Nigerian and African guards (BVN and NIN redaction, phone and account number masking, local-language abuse and scam patterns) can be distributed
  - per-guardrail numbers: runs, triggers by action, latency, cost, errors; shown in the trace page and the cloud dashboards
  - a test helper: `oq.testing.check_guardrail(guard, cases)` runs labelled examples and reports false blocks and misses, so a guardrail is evaluated before it is trusted (precision and recall feed Stage 7)
  - one rule for what a block does at tool stages: `on_block="error_result"` (default: the model reads the reason and can change its approach) or `"stop_run"` (raises `GuardrailViolationError`, for severe cases such as injected instructions found in a tool result); today a `block` from `add_guardrail` always stops the run, while a `ToolGuard` deny returns an error result, and this unifies them without changing either default for existing code

### 5.3 Prompts

- [ ] Versioned prompts with labels (`production`, `staging`); change without redeploying code; used as `Agent(prompt=oq.prompt(name, label=..., variables=...))`

**Exit gate:** a traced agent run shows every model attempt, tool call, cost and guardrail decision; an injected web page is blocked in a test; the same run, exported to LangSmith and to Langfuse, shows the correct span tree, model, tokens, cost and tool calls (live check by the owner with real keys, plus mocked-exporter unit tests, including a failing platform that does not affect the run).

---

## Stage 6: Knowledge (RAG) and memory

Retrieval is built after Observe so retrieval quality can be traced and evaluated from the first version.

### 6.1 Ingestion

- [x] Loaders: files (PDF, HTML, Markdown, text, CSV, JSON, JSONL), URLs (the toolkit's safe client), folders with skipped files reported (`orqestra.knowledge.load`). Still to do: DOCX; connectors for Google Drive and Notion later
- [x] PDF reader (`load_pdf`, `iter_pdf`): LangChain `PyPDFLoader` parity (metadata keys, password, single mode, layout extraction, OCR of images and scans through RapidOCR or any function, lazy reading), plus clean text (ligatures, invisible characters, split words with a document-vocabulary check, running headers and footers removed), sections from bookmarks, page subsets and web addresses
- [ ] Parsers with `parser="auto"` (choose the reader per file and per page)
- [x] Chunkers: recursive, by sentence, by heading (with the heading path), fixed windows, whole; by page through the PDF loader (one document per page); character positions kept for citations; Markdown (fence-aware, setext headings, front matter); code in 31 languages; sizes in tokens; semantic (embedding breakpoints: percentile, std, iqr, gradient); abbreviation-aware sentences in Latin, Arabic, Devanagari, Ethiopic and CJK scripts
- [ ] **Two-path PDF ingest**: fast path (PyMuPDF4LLM) for text PDFs; layout path (Docling, Marker, MinerU or PaddleOCR-VL) for scans, tables, formulas and multi-column pages; the parser is chosen per page
- [ ] **`Element` schema** for multimodal content: type (text, table, figure, image, formula), page, bbox, content, `search_text`, summary, meta. Tables as Markdown or HTML, figures captioned by a vision model, the original crop kept for the answer step
- [ ] Images posted by the user go through the same `Element` path

### 6.2 Embeddings

- [x] `embed()` on the provider interface (OpenAI, Mistral, Together, Fireworks, Qwen, Ollama, Hugging Face); `ModelEmbedder` builds on it. Still to do: Gemini
- [x] Local models through `FunctionEmbedder(model.encode, name=...)` (no extra needed) or Ollama
- [x] Batching, caching, cost tracking per embedding call (charged to the run's budget, in `KnowledgeIndexed` / `KnowledgeSearched`)

### 6.3 Vector stores

- [x] Store interface (`VectorStore`, with `capabilities`); in-memory and SQLite first (SQLite with exact search and FTS5 BM25, no sqlite-vec needed)
- [x] Chroma, Qdrant and FAISS adapters, all passing the conformance kit (`orqestra.knowledge.testing`); plugins through the `orqestra.vector_stores` entry point. Qdrant tested against a real server (Docker 1.21: REST, gRPC, API key, strict mode with automatic payload indexes); Chroma against a real server (`chroma run`: tenants, databases, batching). Still to do: pgvector, Pinecone; Qdrant Cloud and Chroma Cloud not yet tested
- [x] Metadata filters (`F(...)` or dictionaries, one meaning on every store), tenants by run-context attribute
- [ ] **Where the store lives**: the knowledge base owns it, chosen at creation: `oq.knowledge.create("name", store=oq.stores.qdrant(...), embedder=oq.embed("..."))`; `store=` accepts `memory`, `sqlite`, `pgvector`, `qdrant`, Chroma and Pinecone; also configurable in `llm.yml`; retrievers and pipelines built from a knowledge base never see which store it is
- [x] Keyword ranking by the database itself where it can: Qdrant (BM25 on a full-text index on 1.20+, BM25 sparse vectors with server-side IDF before that), SQLite FTS5, Chroma Cloud (opt-in, untested); for the others the knowledge base keeps its own keyword index (`keyword_index=`) and fuses the two lists with reciprocal rank fusion. (The old unused `VectorStore` protocol in core was removed in the hardening pass; this one replaced it.)
- [x] Richer metadata filters: ranges, sets, and, or, not (Chroma: everything but not, refused before the call)
- [x] `Embedder` protocol; one embedding model per knowledge base (a different one raises `EmbeddingMismatchError` before anything is embedded)
- [x] Tenant isolation: filter on the run context's `tenant` attribute (default), `require_tenant=True` to refuse without one; never chosen by the model. Still to do: one collection per tenant (strict)
- [ ] Multimodal: embed each element's `search_text` by default; an image-embedding model as an optional second vector

### 6.4 Retrieval

- [x] Dense search, keyword (BM25), and hybrid search; maximal marginal relevance
- [ ] **Rerankers**: Cohere, Jina, Voyage, and a local cross-encoder; `rerank` as a model kind (already in the catalog kinds)
- [ ] Query rewriting, multi-query. (Citations with source spans: done, `Hit.citation()` carries the character positions and page)
- [ ] Agentic RAG (the agent decides when and what to retrieve): route, rewrite, retrieve, grade, generate, verify
- [ ] Hybrid search as dense + BM25 + reciprocal rank fusion, then rerank
- [ ] Retriever tests on a labeled question set: recall@k, MRR, nDCG, compared across dense, BM25, hybrid and hybrid + rerank in one experiment table
- [ ] Citations with page and bbox, shown as a highlight in the UI; a verify step checks each claim against its cited chunk (hallucination check)
- [ ] RAG guardrails: injection inside retrieved documents, grounding check, tenant isolation
- [x] `oq.knowledge.KnowledgeBase(...)` with `add`, `search`, `delete`, `count`, sync and async (a by-name `create` / `search` waits for knowledge bases in `llm.yml`)
- [x] **`retriever.as_tool(name, description)`** and `kb.as_tool(...)`: search as a tool the agent can call several times; typed `Hit` results (text, source, page, section, score, citation); passages untrusted, returned as citations. Still to do: bbox, figure and table crops as images
- [ ] **`pipeline.as_tool(name, description)`**: a full RAG pipeline (hybrid or single search, reranker, query rewrite, answer, claim verification) as one tool returning a typed `RagAnswer` (text, citations, grounded, confidence); it says "unsure" when the documents do not
- [x] Several knowledge bases as separate tools, each with its own description
- [ ] Rules: tenant and permission filters come from the run context, never from the model; retrieved text is marked untrusted; embedding, rerank and pipeline model calls count toward the `Budget`; each retrieval is one trace span with the scores before and after reranking and the chunks returned

### 6.5 Memory

- [ ] Buffer, summary and vector memory
- [ ] Long-term store shared across threads, per-tenant isolation; separate from `Session` (the session holds what was said, memory holds facts about a user), with the same retention and delete-user-data rules
- [ ] Context compaction policies (the Agent-level compaction, offloading and cache layout are built in Stage 3, "Context management"; here they gain vector recall over saved history and memory-backed summaries)
- [ ] Memory types and rules: facts (a user's preferences, stable details), episodes (what happened in past runs, with outcome), and procedures (what worked, as a skill candidate); each memory has a source (run id), time, confidence and an owner; `memory.add`, `search`, `update`, `forget`; the agent reads memory through a `recall` tool and writes through a `remember` tool that can require approval; a "forget this user" call removes every memory and every derived summary; a memory is never treated as an instruction; conflicting facts keep both with dates, the newer one wins on read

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
- [ ] Coding toolkit inside the sandbox: `bash` (Stage 2.5 tool, now backed by a real sandbox), file read and write, edit, glob, grep (the same tool names and results as the Stage 3 `FileBackend`, so an agent moves from the virtual filesystem to a real sandbox without prompt changes)
- [ ] `Sandbox` details: a code interpreter mode (`run_python` keeps variables between calls inside one session, returns text, files and images, with timeouts and output caps); outputs are written to the filesystem backend; the sandbox is created per run or per user and reused after a resume where the backend allows it, otherwise rebuilt from saved files; no host access, network off by default with an allow-list, secrets never copied in; cost and runtime recorded per call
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
- [ ] **Trace page, one design for local and cloud** (the layout pattern common to current tracing tools: a header, a span tree on the left, a detail panel on the right; our own visual identity, our own icons and wording, nothing taken from another product's branding or assets). The local UI ships the whole page; the cloud adds features on top of it and never a different page
  - **Header**: trace id (shortened, with copy), session link that opens the session, status (OK, error, waiting for approval), total latency, total cost (shows "unknown" when a price is missing, never a fake zero), start time in the viewer's timezone, and trace-level eval badges (for example "trajectory: correct")
  - **Left: span tree** with an icon per kind (agent, model call, tool, retriever, handoff, guardrail, approval wait, subagent, compaction, offload), name, duration, tokens and cost per span, a status mark, collapse and expand, a search box over span names, filters (errors only, slow only, kind), and a switch between Tree, Timeline (waterfall) and Graph views of the same data
  - **Right: span detail** with tabs: Input / Output (messages shown by role: system, user, assistant, tool; tool calls with arguments and results; the model and provider named; collapsible long text), Attributes (all span fields, redacted ones marked), Routing (why this model, attempts, fallback, cost per tier), Events (guardrail checks, approvals, retries), and Feedback and evals; a "+" for custom views
  - **Actions on a span**: copy as JSON, open in playground, add to dataset, add a label or feedback, run an evaluator
  - **Depth**: parent and child spans for agent, subagent, handoff, background task and tool; a repeated node shows attempts; an approval wait shows who, how long and the decision; long text is truncated with "show more"; large payloads are loaded on demand from the store
  - **App layout (prototype: the published trace page, version 3)**: left sidebar that collapses to icons with an animated transition (remembered per user; a menu button on small screens); a project switcher; **Projects page** (one card per project with 24-hour traces, errors, cost, last trace); **project page** with tabs Traces, Spans, Sessions, Evals and metrics, Cost (all local) and Insights, Agent graph, Agent paths, Monitors (cloud, shown locked in local mode with a "Preview in Cloud mode" button); time-range menu, Live toggle, saved views, free-text filter plus Add filter chips, four metric cards with trend lines (traces, P50 and P99, tokens, cost), a sortable trace table with column chooser, row selection, expandable child spans, copy as CSV or JSON. **Clicking a trace opens the trace view as a drawer over the list** (the list stays visible and clickable behind it): drag its left edge to resize, an expand button, previous and next trace (`[` and `]`), Esc to close, and a button that hides the span tree to give the detail more room. The drawer holds the tree, timeline and graph views and the Input/Output, Attributes, Routing, Events, Feedback tabs described above.
  - **Rich content display (prototype version 4)**: Input and Output sections collapse; assistant output that contains markdown is rendered (headings, tables with alignment, lists, quotes, inline and fenced code, links) with a Raw / Rendered toggle; the renderer is our own small safe subset (everything escaped first, no raw HTML, no remote images, only http and https links); status `UNSET`, missing cost or model show as "not reported" and never as zero or OK; foreign traces carry a source badge (framework, fidelity); the span tree has a "Search by span name" box. Specification: `TRACING_REFERENCE.md` section 2.7
  - **AI integrations panel, model menu, filter builder and judge labels (prototype version 10)**: provider keys are added as integrations in a right-hand panel (key, name, test, advanced settings, terms) replacing the earlier dialog; the judge's model menu lists integrations and models with Add Provider; step 1 has a chip filter builder with ten operators; judges get labels with scores; step 3 chooses how the eval runs
  - **Task configuration, simpler Home and trace header (prototype version 9)**: evaluators are configured on a full-page two-pane screen (pick data and an example on the right, connect fields to template variables, run); judge templates work locally with the user's own provider key; the Evaluations tab has an Arize-style empty state; the trace drawer loses its repeated breadcrumb bar; Home keeps only the ask box, recents, three get-started cards, 24 h numbers and recent traces (projects and attention rows moved to Projects and Issues); the Orqy panel is wider and can be resized
  - **Orqy assistant panel and AI provider keys (prototype version 8)**: a collapsible right-hand panel (top bar, trace drawer, Home, Ctrl or Cmd + J) that shows the page, trace and span it can see, answers from stored data without a model (explain a trace, where the time went, what failed, critical issues, evaluation summary), and takes free questions only when the user has connected a provider. One AI providers dialog (OpenAI, Anthropic, Ollama now; others planned) feeds both Orqy and the LLM-judge step; Settings opens it. Spec: TRACING_REFERENCE 2.9
  - **Arize-style Home and evaluator work (prototype version 7)**: Home now opens with a greeting, an ask box (Add context, page chip, model selector; free text says plainly that a model is needed, no invented answers), working suggestion chips (Find critical issues lists the top Signal issues; Build an eval opens the evaluator screen; Summarize experiments points to Cloud), Recent chats (Cloud), Recently viewed project cards with a 24 h sparkline, "What needs your attention" (Signal found N issues in project X, with the Signal footer) and three Get started cards (observe with `orq connect`, evaluate, open the demo project); the earlier KPI strip, quick actions, project cards and recent traces stay below. Evaluate: a new **Evaluators** page (status, last run, pass rate, sample rate, Run now, Pause), a span-name filter and a judge-model connection step on the create screen, and Feedback now creates human evaluation chips. Spec side: `EvaluatorSpec.span_name` and `judge_model`, `client.evals.pause/resume`, and batch `client.scores.add_many` (TRACING_REFERENCE 12b)
  - **Home, Dashboards and Issues pages (prototype version 6)**: the sidebar starts with **Home** (traces, errors, open issues, cost and p95 for 24 hours across projects; "Needs attention" with the top issues; get-started actions; project cards; recent traces that open straight into the trace drawer), then Observe with Projects, Traces, Sessions, **Issues** (live count) and **Dashboards**. Dashboards work locally from stored traces with three built-in boards (Overview, Cost and tokens, Reliability), a project filter and a range filter; each widget has a text alternative and every number can be traced back to rows; custom dashboards, extra widgets, sharing and emailed reports stay Cloud. Issues lists every issue across projects (filters: state, severity, project) and each row opens that project's Signal detail. Not built in the prototype yet: Approvals, Playground, Settings, Docs (they show a note)
  - **Signal tab and evaluation display (prototype version 5)**: a Signal tab per project (first in the tab row, with an open-issue count) that finds issues in stored traces with deterministic rules and shows issues found, issues over time, a sortable detected-issues list and a detail page (overview, why it matters, evidence, proposed fix, example traces) with Create evaluator, Add to dataset, Copy link, Copy issue details, Mute, Mark as fixed; evaluation results appear as chips under the span header, an "N evals" pill in the tree, an Evaluations tab and a Trace evals row in the trace header; neutral results are never shown as passes. Local rules need no model; Orqestra Cloud adds model-written analysis and continuous runs. Specification: `TRACING_REFERENCE.md` section 2.8
  - **Add evaluator** (opened from "+ Evals", the Evaluators menu item, a selected row, or a span): a categorized template picker (custom, response quality, code quality, trajectory, code templates, session, RAG, security, more ways to create) with a search box. Templates that need a hosted judge are marked Cloud. On a local machine the code and rule templates work: keywords, regex, JSON parsable, exact match, max latency, max cost, currency format, expected path, PII and secrets checks, and your own Python code (`oq.evaluator`, design target in `TRACING_REFERENCE.md`). A created evaluator adds a pass or fail column to the trace table and a chip in the trace header and runs over the traces already stored. Cloud adds judge templates, agent-as-a-judge, remote evals, online evaluation on a sample of live traffic, and creation by an assistant.
  - **Local versus cloud**: *local* has everything above for one machine's runs (SQLite store, no login, works offline, export a trace as a file and open a shared file); *cloud* adds teams and permissions, shared and public trace links, retention rules, monitors and alerts, dashboards over many traces, online evals, labeling queues, datasets and experiments, prompt versions with deploy, cost budgets per team, audit log, and an assistant that explains a trace
  - **Rules**: the same span schema and the same component for both; redaction applies before display; a trace opens in under a second for a 1,000-span run (virtualised list); keyboard navigation (up and down through spans); light and dark themes; readable on a laptop and usable on a tablet; no data leaves the machine in local mode
  - **Data needed from Stage 5**: span kind, parent id, start and end time, status, usage with cache read and write split, cost (or unknown), model and provider, routing decision, session id, trace-level scores, and the graph fields already listed; the exporter and the store carry them from the first version so the UI never has to guess
  - **Tests**: a recorded 1,000-span trace renders and scrolls smoothly; a trace with an unknown price shows "unknown"; an error in a deep span is visible from the collapsed tree; redacted fields are marked and never displayed; the same trace file renders identically in local and cloud builds; keyboard navigation reaches every span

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
- [ ] **Measurement method** (so the numbers can be trusted): same tasks, models, tools and budgets in every framework; every framework traced into LangSmith so cost, latency and tokens are read in one dashboard (Orqestra through the slice 1b exporter); wall-clock time also measured outside the tracer, because tracing adds its own overhead; cost recomputed from one shared price table, so differences are not pricing rules; each task run several times and reported as median and spread; raw run data and the harness code published with the results, including where Orqestra loses
- [ ] One reproducible command and a public report, including where Orqestra loses
- [ ] **Frameworks the owner is learning first** (the build comes after hands-on use of each): **OpenAI Agents SDK**, **LangChain / LangGraph (including Deep Agents)**, and **CrewAI**. They are in the comparison for sure; Pydantic AI and Google ADK stay optional. For each, before copying any idea into Orqestra: build the same research agent and the support-triage agent, keep a short note (`docs/frameworks/<name>.md`) with what was easy, what was painful, where context grew, how resume behaved after a kill, and what the trace showed
- [ ] **Per-framework study checklist** (what to look for, so the learning feeds the SDK): OpenAI Agents SDK: handoffs, agents as tools, guardrails, sessions, tracing, run context, approvals, hosted tools; LangGraph and Deep Agents: state graph, checkpointer, interrupts, store, subagents, filesystem backends, summarization and offloading, permissions; CrewAI: roles and tasks, crews and flows, memory, delegation, process types (sequential, hierarchical), how much control you lose for the convenience
- [ ] **Idea ledger** (`docs/framework-ideas.md`): every idea taken from a framework is written as a line (idea, source, where it lands in Orqestra, status), and every idea deliberately not taken is written with the reason; this keeps the SDK additive and deliberate, not a copy

**Exit gate:** the reference system runs deployed, passes the chaos suite and the load test with recorded numbers, and the comparison report is published with raw data.

---

## Stage 10: Cloud and the visual builder

Architecture, data stores, planes, security, reliability, phases and open decisions (D1 to D10) are in `CLOUD_ARCHITECTURE.md`. The items below stay the checklist; that file is the design behind them.

- [ ] `oq.Cloud()` client (reads `ORQESTRA_API_KEY`)
- [ ] Observe in the cloud: same span schema, multi-tenant, dashboards, alerts
- [ ] **Model Gateway**: one OpenAI-compatible endpoint for all providers, bring-your-own keys, fallback, retries, load balancing, semantic cache, rate limits, per-key budgets (built on the same `LLM` code as the SDK, not a second copy: the gateway is a thin server around `LLM`, routing, retry, the rate limiter and `Budget`; it adds API keys, per-key limits and budgets, and shared state in Redis and Postgres)
- [ ] Deployments: `orq deploy`, environments, secrets, versions, canary and rollback, scheduled jobs, webhooks and queues for long runs
- [ ] Triggers (webhook, cron, WhatsApp) and connections (secrets stored per workspace, never in files)
- [ ] Platform: organizations, teams, roles, SSO, audit logs, scoped API keys, usage and billing, regions and data residency
- [ ] **Agent Builder**: drag-and-drop canvas over the flow spec, config panels generated from the node registry, "view as YAML or Python" toggle, run any node from the canvas, Monaco editor for code nodes
- [ ] The canvas reuses the Stage 9 graph component and shows a deployed run's Execution view on top of the flow it came from; an agent's `agent.graph()` can be imported as a starting canvas (read-only first); the cloud keeps the same span schema, so a graph looks the same locally and in the cloud
- [ ] Studio: notebooks and editor in the browser with secrets injected
- [ ] Integrations: Paystack, Flutterwave, Termii, GIG Logistics, WhatsApp, mobile money
- [ ] Redis and Postgres backends for `HealthStore`, `BudgetStore`, `IdempotencyStore` and the rate limiter, so many workers share one verdict and one budget
- [ ] **Deploy agents as endpoints**: `orq deploy ./agent.py` (or "Deploy" in the console) publishes an `oq.Agent`, a flow or a deep agent as: (a) an OpenAI-compatible endpoint where the agent is addressed as a model (`model="agent:support"`, `/v1/chat/completions` and `/v1/responses`, streaming, tool-call and usage fields filled in, extra Orqestra fields such as `run_id` and `trace_id` in a documented extension block), (b) a native run API (`invoke`, `stream`, `resume`, `decide`, `get_run`), and (c) optional triggers (webhook, cron, WhatsApp). Each deployment has versions, environments, secrets, per-key budgets and rate limits, health checks, canary and instant rollback, and its runs appear in the same trace page as local runs
- [ ] **Endpoint contract tests**: the official OpenAI client libraries (Python and JavaScript) work against a deployed agent and a hosted model with only a changed `base_url` and key; streaming, tool calling and structured output are covered; unsupported parameters return a clear error, not silence
- [ ] **Console pages** for the cloud: Deployments (status, version, traffic, errors, cost), Gateway keys and budgets, Models (base and fine-tuned), Fine-tuning jobs, Datasets, Evaluations, Traces (the Stage 9 page), Approvals inbox, Skills registry, Team and billing; all read the same stores and span schema as the local UI

**Exit gate:** a flow built on the canvas deploys, serves traffic through the gateway, is traced, and can be edited as code and shown back on the canvas.

### 10.0 Orqestra Proxy (our own model gateway; open source and self-hosted first, hosted in the cloud later)

Decided 2026-10-29. One OpenAI-compatible server in front of every provider, run as one more container in a `docker-compose` (`orq proxy`). It is **built on the same `LLM`, routing, retry, rate limiter, `Budget`, guardrail and tracing code as the SDK**, so it is a thin server and not a second copy, and it does not wrap or copy any other gateway. The SDK works with or without it: `oq.LLM("proxy:my-alias")` (or any OpenAI client pointed at it) talks to it, and `oq.LLM("openai:gpt-4o")` still goes direct.

How it looks in an app (compose file, `proxy.yml`, keys, chatbot and agent code, errors the caller sees): `PROXY_USAGE.md`.

Build order inside the proxy: the SDK parts first (they exist or sit in the hardening gate), then the server, then keys and spend, then the console.

- [ ] **Server**: `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`; streaming; tool calls and usage filled in; Orqestra extras (`run_id`, `trace_id`, cost, which model answered) in a documented extension block and response headers
- [ ] **Model aliases and routing**: a public name (`smart`, `cheap`, `africa-fast`) maps to one model or a list; weighted, cheapest, fastest and least-loaded choice; the same `Routing`, `Retry` and `Fallback` classes the SDK uses (built)
- [ ] **Fallbacks and health**: retries, fallback chains, circuit breaker and cooldown, shared by all workers through Redis (the hardening-gate interfaces)
- [ ] **Caching**: exact-match response cache and a semantic cache (Redis or the vector store), per-key and per-alias switches, a `Cache-Control`-style request override, hit and saved-cost counters; provider prompt caching kept and counted separately (built in the adapters)
- [ ] **Rate limiting**: requests and tokens per minute and calls in flight, per key, user, team, alias and provider; the own-traffic limiter from the hardening gate, with a shared Redis version; a clear 429 with `Retry-After` for the caller
- [ ] **Virtual keys**: `orq-...` keys with an owner, expiry, allowed models and aliases (**model access**), allowed endpoints, limits and a budget; keys are stored hashed; create, rotate, revoke and list from the CLI, the API and the console
- [ ] **Budgets and cost tracking**: per key, user, team, alias and project; soft alert and hard stop; spend written per request to Postgres (tokens, cost, model, latency, key, tags); daily and monthly rollups; export to CSV; uses the same price layers as the SDK (override, live list, shipped catalog), and unknown prices are flagged, never counted as zero
- [ ] **Guardrails**: the Stage 5.2 `oq.Guardrails` applied at the proxy on input and output, per key or alias; block, redact or flag; decisions recorded per request
- [ ] **Observability and logging**: the same spans and events as the SDK, so proxy requests appear in the same trace page; exporters for OTLP, Langfuse, LangSmith and files; **S3 or other object-store logging** (request and response, redactable, per key switch); alerts on errors, latency and spend
- [ ] **Prompt management**: `model="prompt:support-reply@production"` style calls resolve a versioned prompt (Stage 5.3) at the proxy, so a prompt changes without a code change
- [ ] **Batches and files**: `/v1/batches` and `/v1/files` surfaced uniformly, sent to the provider's batch API where it has one and run as a bounded local queue where it does not (the Stage 11 line "Batch API, Files API" is the same work)
- [ ] **Pass-through endpoints**: a provider's own API (for example an Anthropic or Gemini native path, or a provider's fine-tuning or file endpoint) forwarded through the proxy with the same key check, limits, spend and logging, for features the common format does not cover
- [ ] **Safety of the proxy itself**: keys never logged, provider keys read from a secret store and never returned, request size and time limits, SSRF-safe pass-through (an allow list of hosts), tenant isolation on every query, an audit log of admin actions
- [ ] **Admin API and console page**: keys, aliases, budgets, spend by key and model, request log with a link to the trace, cache and rate-limit views; reads the same stores as the cloud console
- [ ] **Deploy**: a `docker-compose.yml` (proxy, Postgres, Redis), a Helm chart later, `/health` and `/ready`, config in one `proxy.yml` that reuses the `llm.yml` model and provider blocks
- [ ] **Tests**: mocked-provider tests for each feature; a load test (many keys, a 429 storm, a dead provider that recovers, cache stampede); a compatibility test with the official OpenAI client libraries; one live smoke script for the owner

**Which of these already exist in the SDK (so the proxy reuses them):** routing, retry with `Retry-After`, fallback, per-model health cooldown, `Budget`, price tracking, structured usage and cost per call, prompt caching in the Anthropic and OpenAI adapters, the shared error types. **Not built yet:** the response cache (Stage 3 list), the own-traffic limiter (hardening gate), guardrails (Stage 5.2), versioned prompts (Stage 5.3), tracing (Stage 5.1), and everything about keys, spend storage, batches, pass-through, logging to object stores and the server itself.

### 10.1 Other agent frameworks: observe first, deploy later

Design and build order: `FRAMEWORK_INTEGRATIONS.md`. Starts only after local tracing (`TRACING_REFERENCE.md` steps 1 to 8) works; the cloud parts start after cloud observe (`CLOUD_ARCHITECTURE.md` phase 1) passes its gate. Goal: build with the Claude Agent SDK, OpenAI Agents SDK, LangChain or LangGraph, smolagents or CrewAI, then use Orqestra to monitor and, later, deploy.

- [ ] **F1 foreign span fields and mapper interface**: optional `Span` fields (`source`, `framework`, `framework_version`, `fidelity`, `raw_kind`), mapper tables as versioned data, generic OTLP mapper, "not reported by <framework>" in the page
- [ ] **F2 local OTLP receiver** `orq serve-otlp` and `orqestra.integrations.otel_env` / `otel_provider`, so other frameworks can write into the local trace page with no account
- [ ] **F3 OpenInference and GenAI mappers** (smolagents, CrewAI, LangChain and LangGraph through LangSmith's OTel mode)
- [ ] **F4 Claude Agent SDK mapper** (`claude_code.interaction`, `llm_request`, `tool`, permission waits as approval spans, subagent nesting, `TRACEPARENT` linking)
- [ ] **F5 OpenAI Agents SDK adapter** (`OrqestraTraceProcessor`)
- [ ] **F6 cloud OTLP ingest** (`/v1/otlp/v1/traces`), server-side redaction and privacy mode, orphan-span handling, idempotency, tenant isolation
- [ ] **F7 source badges and fidelity in the trace page**, `orq connect <framework>` and one connect guide per framework
- [ ] **F8 optional logs and metrics endpoints** (Claude Agent SDK sends them separately)
- [ ] **Deploy D1 to D3**: container first (versions, secrets, canary, rollback, endpoint, traces; no durable resume or approvals promised), then a thin entrypoint contract, then per-framework durable wrappers where a test proves them. Highest-risk workload we host, so it follows the sandbox work
- [ ] **Rules**: telemetry never breaks the user's agent; privacy applied again on our side; every mapper has a recorded fixture and a version range; fidelity always shown, nothing invented

**Exit gate:** a small agent built with each of OpenAI Agents SDK, LangGraph and the Claude Agent SDK shows in the trace page with a correct tree, tokens and tool calls (locally, then in the cloud), its source badge is right, privacy modes are enforced on our side, and the fixture and live-script tests pass. Deploy has its own gates per phase.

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

### 11.2b Two ways in, one spec (code and no code)

People fine-tune in two ways: in code or notebooks, and by clicking through a UI. Both must be first-class and must produce the same thing.

- [ ] **`FineTuneSpec`**: one typed, versioned, serialisable description of a job (base model, dataset version, method, hyperparameters, hardware, eval set, budget cap, output name). Code, CLI and console all create this same object; a spec made in the console can be exported as a YAML file or Python snippet, and a spec file can be opened in the console
- [ ] **Code path**: `oq.finetune` library: `oq.finetune.run(spec)` runs on a local GPU, a notebook (Colab or similar) or Orqestra Cloud with the same call (`target="local" | "cloud"`); starter notebooks for common cases (SFT with LoRA or QLoRA on a custom dataset, DPO, distillation, an African-language preset); progress, loss and checkpoints stream into the same trace and run pages as cloud jobs
- [ ] **No-code path**: the console wizard (pick base model, upload or build a dataset, choose a preset such as "follow our tone", "answer from our documents", "classify tickets", "African language", review the generated spec and the cost and time estimate, start, watch, evaluate, deploy)
- [ ] **Presets**: tested hyperparameter presets per model size and method, with plain-language names and an Advanced panel that shows the raw spec
- [ ] **Training engines are pluggable**: the library defines an `Engine` interface; engines can wrap open-source training libraries (for example Unsloth, TRL and PEFT, Axolotl; licenses and current features to be checked when we build) and partner APIs; a job records engine name and version; switching engine does not change the spec
- [ ] **Same results either way**: a job started in code and the same spec started in the console give the same artifacts, the same lineage record and the same eval report; both appear in one jobs list
- [ ] **Efficiency goals** (targets, to measure): LoRA and QLoRA runs on a single consumer or mid-range GPU for small and mid-size models; memory and speed numbers published per preset, with the engine used
- [ ] **Local before cloud**: `oq.finetune.run(spec, target="local")` works without an account; the cloud adds managed GPUs, queues, quotas, the model registry and one-click deploy
- [ ] **Tests**: spec round-trip (console to file to code and back) is lossless; a tiny model trains for a few steps in CI on CPU or a small GPU and produces a loadable adapter; the eval gate blocks a worse model; a stop request really stops the job; lineage lists every dataset version used

### 11.3 Hosting

- [ ] Serverless endpoints that scale to zero, dedicated GPU endpoints, autoscaling
- [ ] Many LoRA adapters on one base model, quantized variants, batch inference jobs
- [ ] Deploy any model from the registry or from Hugging Face
- [ ] The hosted model appears as `orqestra:<endpoint>` through the generic OpenAI-compatible provider from Stage 1, with a normal provider as fallback
- [ ] **Fine-tune from the console and the SDK**: a guided flow (pick base model, pick dataset version, pick method and settings, see a cost and time estimate before starting, start, watch loss curves and live logs, see the automatic eval against the base model, deploy with one click); the same through `cloud.finetune.create(...)` and `orq finetune ...`
- [ ] **Serve the result through the OpenAI-compatible endpoint**: the fine-tuned model gets a stable model name (`ft:<workspace>/<name>:<version>` or `orqestra:<endpoint>`), works with the official OpenAI client libraries by changing `base_url` and key, supports streaming, tools and structured output where the base model does, and can be used inside an `oq.Agent` like any provider model, with fallback to the base model
- [ ] **Tenant safety for training**: training data and resulting weights belong to one workspace and are never used to train anything else; datasets are PII-redacted before training (reviewable); encryption at rest; deletion of a dataset or model removes derived artifacts; a record of which data trained which model version (lineage); region choice for data residency
- [ ] **Cost safety**: a per-job and per-workspace spending cap, an estimate shown before a job starts, and a stop button that really stops billing

### 11.4 Closed loop

- [ ] Traces feed datasets, datasets feed fine-tuning, the eval gate decides, canary rollout, instant rollback; triggers (manual, threshold, performance drop) and a per-tenant budget

**Exit gate:** documents become a dataset, a LoRA job runs, an eval compares it with the base model, the model deploys, and the `orqestra:` model serves traffic with a provider fallback.

---

## Built for Africa, usable worldwide

These apply to every stage. They are why Orqestra exists, so each one gets a test or a documented decision, not a wish. Items about laws, prices and network facts must be checked against current sources before we state them in public docs.

- [ ] **Works on poor networks**: every network call has timeouts, retries with backoff and resumable streams; large responses and traces are compressed; the local trace page, the CLI and the SDK work fully offline except for the model call itself; cloud sync queues and catches up after an outage (already the exporter rule in `TRACING_USAGE.md`)
- [ ] **Runs on small and local models**: Ollama and other local servers are first-class providers; routing can prefer a local model and escalate to a hosted one; prompts and tool schemas stay compact so small models cope; a documented "runs on a laptop, no cloud" path
- [ ] **Cost is visible and capped in local currency**: show cost in USD and in NGN, GHS, KES, ZAR and others with a dated exchange rate you can override; per-user, per-agent and per-day caps (`Budget`) are on by default in templates, so a bad loop cannot ruin a small business
- [ ] **African languages measured, not assumed**: token counts and cost for Yoruba, Hausa, Igbo, Swahili, Amharic, Zulu, Pidgin and others are tracked separately because many tokenizers split them into more tokens (more cost); eval datasets and a small public benchmark per language; language detection and a "reply in the customer's language" option in templates; fine-tuning presets (Stage 11)
- [ ] **Mobile-first channels**: WhatsApp, SMS and USSD flows as first-class triggers and tools; voice notes in, voice replies out (speech tools in the toolkit); short-message formatting (no markdown on SMS); session identity by phone number handled with consent
- [ ] **Local payments and services**: Paystack, Flutterwave, M-Pesa and other mobile money, bank transfer verification, logistics and Termii-style messaging as toolkit integrations, each with sandbox mode, idempotency keys and approval before money moves (`oq.toolkit`, Stage 2.5 and Stage 10)
- [ ] **Data protection by default**: capture modes and redaction (`TRACING_USAGE.md` section 6); guard packs for BVN, NIN, phone, account number and national ID masking across countries; per-tenant region choice and retention rules in the cloud; deletion of a user's data across traces, memory and datasets; a plain-language privacy page for each product. (Nigeria's data protection act, South Africa's POPIA, Kenya's and Ghana's laws are relevant: confirm current text and any cross-border transfer rules with a lawyer before launch.)
- [ ] **Data residency in the cloud**: decision D2 in `CLOUD_ARCHITECTURE.md` (region) gets an African option or a clear statement of what is not possible yet; self-hosting guide for businesses that must keep data in-country
- [ ] **Affordable and payable**: free local tier forever; cloud plans billed in local currency through local payment methods; usage-based pricing with a hard spending cap; student and community programme
- [ ] **Teaching and community**: docs and starter projects written with African examples (shops, clinics, schools, farms, logistics, fintech); translated quickstart in at least French, Swahili and Hausa; examples that work on a free tier; contribution guide, issue labels for newcomers, and a public skills and guards registry (Stage 3.4) where people share African-business packs
- [ ] **Reliability under load shedding and outages**: durable runs resume after a crash or power loss (Stage 4), approvals survive restarts, and the local store is crash-safe (WAL mode, tested by killing the process mid-write)
- [ ] **Exit check**: a documented demo that runs end to end on a mid-range laptop on a slow connection with a local model, answers in a local language, takes a mobile-money payment in sandbox mode with approval, and shows its full trace offline

## Stage 12: Later

- [ ] Voice and realtime agents (realtime models are already in the OpenAI catalog)
- [ ] Batch API, Files API and provider fine-tuning APIs surfaced uniformly
- [ ] Multi-region cloud, enterprise features, on-prem and edge deployment, low-bandwidth modes
- [ ] Local-language support (Yoruba, Hausa, Igbo, Swahili, Pidgin) across evals and fine-tuning presets

---

## Dependency map

(Stage 10.1, other frameworks: needs Stage 5.1 for the span schema and local store, Stage 9 for the page, Stage 10 for the cloud, and the sandbox work before any deploy of foreign code.)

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
| 8 | **Content Radar**: reads the latest videos from a few YouTube channels (YouTube Data API, free key), summarises them, drafts a LinkedIn or X post about the best one; approval before anything is posted; input and tool guardrails (off-topic, length, unapproved links, secrets); memory across days (videos already covered, drafts rejected) | Stage 2 (tools, approvals), Stage 3 (Agent, sessions), Stage 5.2 (guardrails), Agent slice 1b (LangSmith) | Built first on the OpenAI Agents SDK, LangGraph and CrewAI, then on Orqestra, and compared on cost, latency and approval behaviour; also the first "pause, restart, approve the next day" test. Start with YouTube and LinkedIn; X posting may need a paid API tier (to confirm). Variants to try later: inbox triage (Gmail), job hunter (search plus a Sheet) |

---

## Working rules

- New code adds files and fields with defaults; it does not rename or remove what shipped.
- Run `scripts/sync_exports.py` and the full test suite after every delivery, and commit before applying the next one.
- Strict typing (pyright, `mypy --strict`) and ruff stay green.
- Provider facts (models, prices, parameters) are taken from current provider documentation and dated in the catalog.
