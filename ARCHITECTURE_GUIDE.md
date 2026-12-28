# Orqestra: how it is built, why, and what it costs

A guide to the architecture of the Orqestra SDK as it stands on **2026-12-19** (branch `tool-loop-and-conformance`,
commit `f1aa92f`). For each decision it covers what was decided, why, where it lives in the code, what is good about
it, and what it costs. The aim is that you can explain and defend every part of the SDK yourself, to a
contributor, a customer or an investor.

Every statement here was checked against the code on that date. Three labels keep things honest:

- **Exists**: built and covered by tests.
- **Partly**: built, but with a known gap, or not yet checked against a live service.
- **Planned**: designed or named, but no working code.

---

## Contents

1. [The whole system on one page](#1-the-whole-system-on-one-page)
2. [The life of one call](#2-the-life-of-one-call)
3. [The decisions, one by one](#3-the-decisions-one-by-one)
   - Foundations: 3.1 to 3.6
   - Models: 3.7 to 3.10
   - Tools and safety: 3.11 to 3.14
   - Agents: 3.15 to 3.17
   - Observability: 3.18 to 3.19
   - Packaging and quality: 3.20 to 3.23
4. [Weaknesses across the codebase](#4-weaknesses-across-the-codebase)
5. [How it compares](#5-how-it-compares)
6. [Questions you will be asked, and honest answers](#6-questions-you-will-be-asked-and-honest-answers)
7. [Learning the code in a week](#7-learning-the-code-in-a-week)
8. [Glossary](#8-glossary)

---

## 1. The whole system on one page

### The numbers

| What | Size |
|---|---|
| Source code (`src/orqestra`, Python) | about 44,000 lines |
| Test code | about 20,600 lines, 1,408 test functions, about 2,950 test cases once parametrised |
| Top-level public names (`oq.X`) | 49 |
| Names in public modules (`oq.errors.X`, `oq.tools.X`, ...) | about 700 |
| Error types | 91 (was 129 before the pre-1.0 trim: aliases and errors for unbuilt features removed) |
| Base dependencies | `httpx2`, `pydantic`, `pyyaml`, `rich`, `certifi`, `typing-extensions`, `truststore` (Windows and macOS) |
| CI | lint, `mypy --strict`, export check, tests on Linux, macOS and Windows with Python 3.11 to 3.13, wheel build and install. All green on `f1aa92f`. |

Where the code is:

| Package | Lines | What it does |
|---|---|---|
| `core/` | 15,700 | Types, messages, errors, events, settings, run context, budgets, hooks, store interfaces. Imports nothing else from Orqestra. |
| `llm/` | 10,200 (plus JSON catalogs) | The `LLM` client, provider adapters, retry, routing, fallback, pricing, streaming, structured output. |
| `tools/` | 3,900 | `@tool`, schemas, the executor (guards, approvals, never twice), the tool loop. |
| `toolkit/` | 3,900 | Ready-made tools: search, pages, Wikipedia, arXiv, files, data, HTTP, a Python sandbox. |
| `agents/` | 2,400 | `Agent`, the run engine, handoffs, sessions, durable runs. |
| `observability/` | 2,400 | Spans built from events, SQLite trace store, OpenTelemetry export, a live terminal view. |
| `mcp/` | 1,500 | Model Context Protocol client (stdio and HTTP). |
| `storage/` | 1,000 | SQLite, Postgres and Redis store implementations. |
| `knowledge/` | 4,700 | Knowledge bases: loaders, splitters, embedders, filters, five vector stores (memory, SQLite, FAISS, Qdrant, Chroma), dense, keyword and hybrid search, search as a tool. |
| `ui/` | 600, plus a 1,144-line HTML page | The local trace UI (`orqestra ui`). |
| `cli/` | 230 | `orqestra ui`, `orqestra traces`. |

### The layers

```
                 apps, notebooks, your code
                            │
        ┌───────────────────┼─────────────────────┐
        │   cli/   ui/   (config, integrations: planned)
        │                   │
        │   agents/  ── Agent, run engine, handoffs, sessions, durable runs
        │                   │
        │   knowledge/ ── loaders, splitters, embedders, vector stores, search as a tool
        │                   │
        │   tools/   toolkit/   mcp/   hosted/
        │                   │
        │   llm/     ── LLM client, providers, retry, routing, fallback, prices
        │                   │
        │   core/    ── messages, types, errors, events, settings, RunContext, Budget, protocols
        └─────────────────────────────────────────┘

        observability/ listens to events from every layer; nothing below it imports it.
        storage/ implements interfaces that core/ defines.
```

The rule: **a layer imports only from layers below it.** Checked on 2026-12-19 with `grep`: `core/` imports nothing
else from Orqestra, `llm/` imports only `core/`, `tools/` imports only `core/` and `llm/`.

### The one idea behind it

Orqestra's promise is *"the AI SDK people trust when an AI handles real money"* (from `SCOPE.md`). Almost every
decision follows from that:

- **never do a risky action twice**;
- **never spend past a budget**;
- **survive a crash**;
- **show everything that happened**;
- **say "unknown" when you do not know**, rather than guessing.

When a choice below looks heavier than other frameworks, this promise is usually why.

---

## 2. The life of one call

Follow `agent.run("Refund order 1001")` from start to finish. Each step names the file where it happens.

1. **The agent starts a run** ([agents/agent.py](src/orqestra/agents/agent.py), [agents/loop.py](src/orqestra/agents/loop.py)).
   - It creates a `RunContext` with an id, a budget, a deadline, a cancellation token and an event bus.
   - It loads the session, if there is one, and takes a lock so only one run uses that session at a time.
   - It runs the input guardrails and emits `RunStarted`.
2. **The run is made of segments.** Each segment is one agent working through a `ToolLoop` ([tools/loop.py](src/orqestra/tools/loop.py)): call the model, run the tools it asked for, repeat.
3. **The model call** goes through `LLM.achat` ([llm/client.py](src/orqestra/llm/client.py)).
   1. The router plans a chain of models: one model if you named it, or several ordered by priority or cost.
   2. `_begin` validates the request and checks the model's capabilities (tools, images, JSON output) **before any network call**. It runs `llm.before` hooks, which can change the request or answer from a cache, then emits `LLMRequestStarted`.
   3. `reserve_call` reserves the worst-case cost in the budget. If that wouldn't fit, the call is refused before it is sent.
   4. `run_with_retry` calls the provider adapter, with retries and backoff on the same model.
   5. If that model fails for good and the error allows it, the next model in the chain takes over (fallback). Each try is recorded as an `Attempt`.
   6. `_finish` applies the price, settles the budget with the real usage, parses typed output, runs `llm.after` hooks and emits `LLMRequestCompleted`.
4. **The provider adapter** ([llm/providers/](src/orqestra/llm/providers/)) turns Orqestra's neutral request into that company's HTTP format with `httpx2` (the maintained fork of `httpx`), and turns the answer back. Errors become Orqestra error types.
5. **Tools.** If the model asked for tools, the `ToolExecutor` ([tools/executor.py](src/orqestra/tools/executor.py)) runs each call through:
   - resolve the tool and check its arguments;
   - `tool.before` hooks;
   - guards (deny lists, call limits, argument rules);
   - approval (no approval handler means **denied**);
   - the run itself, with timeout, retries and cancellation;
   - `tool.after` hooks and events.

   A tool with `side_effects=True` takes the "never twice" path (section 3.13).
6. **Results go back to the model** as tool-result messages. The loop repeats until the model answers, a limit stops
   it, or a handoff passes the conversation to another agent (a new segment).
7. **The run ends.** Output guardrails run, the session is saved (with a version check), a checkpoint is saved if the
   agent is durable, and `RunCompleted` is emitted. You get an `AgentResult` with the output, steps, usage and cost.
8. **Throughout,** every step emitted typed events. If you called `oq.observability.trace(agent)`, a `Tracer` turned
   those events into spans and wrote them to SQLite as they happened. That is what `orqestra ui` shows.

If you can explain these eight steps, you can explain Orqestra.

---

## 3. The decisions, one by one

Each decision has the same parts: **what**, **why**, **where**, **good**, **cost**, and **if asked**: a short
answer you can give.

### Foundations

#### 3.1 Dependencies flow one way

- **What.** Layers are `core` ← `llm` ← `tools` ← `agents` ← `cli`/`ui`. When a lower layer needs something from a
  higher one, `core` defines an interface (a `Protocol`) and the higher layer implements it.
- **Why.** So each layer can be understood, tested and replaced on its own. A provider fix can't break agents in a
  hidden way, and someone using only `LLM` doesn't load agent code.
- **Where.** `ARCHITECTURE.md` rule 1. Interfaces are in [core/protocols.py](src/orqestra/core/protocols.py).
- **Good.** It holds, and CI enforces it: `scripts/check_layers.py` (run in the lint job, tested in
  `tests/unit/core/test_layers.py`) fails on any import of a higher layer, any facade import (`import orqestra`) inside a
  package, and any import of a planned package. The code really does stack: `Agent` is built on `ToolLoop`, which is built on
  `ToolExecutor` and `LLM`. Nothing is duplicated between layers.
- **Cost.**
  - Interfaces add indirection: a reader has to jump from a protocol to its implementations.
- **If asked.** "Each layer depends only on the ones below it. You can use the model client without the agent code,
  and replace a store or provider without touching anything above it."

#### 3.2 Async at the core, a thin sync bridge on top

- **What.** All real work is `async`. Synchronous methods (`chat`, `run`, `stream`) hand the coroutine to **one
  background event loop on its own thread** and wait for the result (`run_sync` in
  [llm/streaming.py](src/orqestra/llm/streaming.py)).
- **Why.**
  - One implementation instead of two copies that drift apart.
  - Sync calls must work in plain scripts, web handlers and Jupyter. Jupyter already runs an event loop, which
    makes `asyncio.run()` fail there. A separate loop thread avoids that.
- **Good.**
  - `llm.chat("hi")` works everywhere, including notebooks, which is where most people try a library first.
  - The run context is copied across with `contextvars.copy_context()`, so the active run still applies.
  - Calling sync from Orqestra's own loop raises a clear error instead of deadlocking.
- **Cost.**
  - **A hidden thread.** Stack traces from sync calls cross threads and are harder to read.
  - Objects tied to an event loop (HTTP connection pools, for example) live on the background loop for sync calls,
    and on your loop for async calls. **Not verified:** mixing `chat` and `achat` on the same `LLM` object across
    loops in a long-running server. Write a test for it before someone hits it in production.
  - Sync calls from many threads all queue onto one loop. That's fine for I/O-bound work; it is not parallelism.
- **If asked.** "Async inside, one implementation. Sync methods run on a background loop, so they also work in
  Jupyter."

#### 3.3 Messages are provider-neutral blocks

- **What.** A message is a role plus a list of typed blocks: text, image, audio, video, document, tool call, tool
  result, thinking. Anything provider-specific goes in `provider_metadata` and is sent back untouched.
- **Where.** [core/messages.py](src/orqestra/core/messages.py), [core/blocks.py](src/orqestra/core/blocks.py).
- **Why.** One conversation can move between OpenAI, Anthropic and Gemini. Fallback and routing depend on that.
- **Good.**
  - Fallback works mid-conversation.
  - Saved sessions and checkpoints are plain JSON.
  - Reasoning signatures, which some providers need sent back, survive the round trip in `provider_metadata`.
- **Cost.**
  - Neutral means lowest common denominator plus escape hatches. A brand-new provider feature needs a new block
    type or lives in metadata until then.
  - Each adapter has a translation file of several hundred lines (Anthropic 869, Gemini 733). These are the files
    most likely to break when a provider changes its API.
- **If asked.** "One message format for every provider, so a conversation and its tool calls can move to another
  model without being rewritten."

#### 3.4 One `RunContext` carries everything about a run

- **What.** Every call belongs to a `RunContext`. It holds the run id, budget, deadline, cancellation token, event
  bus, clock, step counter and the record of side effects. It is passed explicitly or found through a context
  variable (`current_run_context()`).
- **Where.** [core/context.py](src/orqestra/core/context.py).
- **Why.** Budgets, deadlines, cancellation and tracing must cover nested calls: an agent calling a tool that calls
  another agent. One object makes "this run" mean the same thing everywhere.
- **Good.**
  - Child contexts share the budget and cancellation with their parent.
  - A fake clock makes timeouts and backoff testable without waiting.
  - Tenant and caller identity can travel here instead of in anything the model can fill in.
- **Cost.**
  - It is a large object (the file is 1,194 lines with `Budget`), and implicit context variables can surprise
    people who expect plain function arguments.
  - It mixes several concerns. Splitting the budget out would make it easier to read.
- **If asked.** "Every call knows which run it belongs to, so the budget, deadline, cancellation and trace hold
  across nested agents and tools."

#### 3.5 Events are the backbone

- **What.** Everything that happens emits a typed event: run started, model call started and finished, retry
  scheduled, fallback triggered, tool requested, started and finished, approval requested, handoff, guardrail,
  budget warning. There are about 65 event types, versioned, with JSON round trip.
- **Where.** [core/events.py](src/orqestra/core/events.py) (`EventBus`, all the event classes).
- **Why.** `ARCHITECTURE.md` rule 9: *"Agents emit events, never import the tracer."* Tracing, the console view,
  the trace UI and any future monitor are listeners, so none of them needs code inside the agent loop.
- **Good.**
  - Tracing came later and needed no changes in agents or tools.
  - A handler that raises is logged and counted, and the run continues: observability can't break a run.
  - Events carry consecutive sequence numbers per run.
- **Cost.**
  - **Event schemas are now a public contract.** Changing a field breaks saved traces and outside listeners, and
    `EVENT_SCHEMA_VERSION` with migrations is the price.
  - `events.py` is 1,876 lines: hard to navigate.
  - Async handlers are scheduled as tasks, so ordering across async listeners is "best effort" unless you
    `await flush()`.
- **If asked.** "Every step emits a typed event. Tracing, the UI and monitors listen to those events, so
  observability is never wired into the agent logic."

#### 3.6 Configuration: Pydantic models, YAML and environment, secrets only by reference

- **What.** `Settings` is a Pydantic model. Python code and `llm.yml` are two views of the same model. Secrets are
  environment variable names, never values in files. Environment overrides use the `ORQESTRA_` prefix.
- **Where.** [core/settings.py](src/orqestra/core/settings.py).
- **Good.**
  - Configuration is typed and validated.
  - A key pasted into a config file is refused (`SecretInConfigError`).
- **Cost.**
  - **The prefix is strict:** an unknown `ORQESTRA_*` variable makes `Settings` fail. That catches typos, but it
    also surprises people (tests use `OQTEST_*` because of it). Document it loudly, or turn it into a warning.
  - `settings.py` is 1,286 lines.
- **If asked.** "Configuration is typed and validated in Python or YAML, and keys stay in the environment."

### Models

#### 3.7 Our own HTTP adapters, not the providers' SDKs

- **What.** Each provider is a folder with its own translation to and from its HTTP API, using `httpx2`. The
  `openai`, `anthropic` and `google-genai` packages are not used. OpenAI-compatible providers (Groq, Together,
  DeepSeek, Fireworks, Mistral, xAI, OpenRouter, Qwen, Ollama, Moonshot) share one base class.
- **Where.**
  - [llm/providers/_base/openai_style.py](src/orqestra/llm/providers/_base/openai_style.py) and [http.py](src/orqestra/llm/providers/_base/http.py)
  - [anthropic/translate.py](src/orqestra/llm/providers/anthropic/translate.py) and [gemini/translate.py](src/orqestra/llm/providers/gemini/translate.py)
- **Why.**
  - A light install: one HTTP library instead of five SDKs with their own dependencies and version conflicts.
  - Uniform errors, retries, timeouts and stream recovery across providers.
  - Control over TLS behind antivirus software and company networks (`truststore`).
- **Good.**
  - The base install is small.
  - Every provider behaves the same under failure: same error types, same retry rules, same stream recovery
    before the first word.
  - No surprise breakage from a vendor SDK release.
- **Cost.** This is **the biggest long-term cost in the SDK.**
  - You own every API change from every provider: new fields, new streaming formats, new tool types, deprecations.
    Vendor SDKs get those updates on day one; you get them when someone notices.
  - New features (new reasoning settings, new hosted tools) arrive late.
  - Five folders are stubs: `azure_openai` (4 lines), `cohere`, `nvidia` and `vllm` (0 lines).

  A recorded-response suite exists (`tests/cassettes`, `tests/conformance`); keep it growing and run live checks
  before each release.
- **If asked.** "We talk HTTP directly so the install stays small and every provider fails, retries and streams the
  same way. The price is that we keep up with API changes ourselves, so a conformance suite runs for each
  provider."

#### 3.8 A dated catalog of capabilities and prices

- **What.** Each provider folder has a `models.json` with each model's capabilities (tools, vision, JSON output,
  reasoning, temperature support) and prices. Each file records `verified_on` and `source`; for example, OpenAI's
  says `"verified_on": "2026-10-12"` with the official URLs.
- **Where.** [llm/capabilities.py](src/orqestra/llm/capabilities.py), [llm/pricing.py](src/orqestra/llm/pricing.py),
  `llm/providers/*/models.json`.
- **Why.**
  - A request a model can't serve fails **before** the network call, with a clear error, instead of a paid 400 or a
    silently ignored parameter.
  - Cost is known per response.
  - **An unknown price is reported as unknown, never as $0.** A budget refuses an unpriced model unless you allow
    it.
- **Good.**
  - Honest cost reporting.
  - Clear errors (`UnsupportedFeatureError`, `CapabilityMismatchError`).
  - `LLM.refresh_prices()` exists for updates.
- **Cost.**
  - **Prices and model lists go stale.** OpenAI's file was checked two months before this guide. If the catalog is
    wrong, the pre-flight check refuses a valid request or allows an invalid one.
  - Someone has to re-verify these files on a schedule, which is ongoing work.
- **If asked.** "Each model's abilities and prices are in a catalog with the date and official source. Requests
  are checked before they are sent, and an unknown price stays unknown instead of showing $0."

#### 3.9 Retry, fallback and routing are three separate mechanisms

- **What.**
  - **Retry**: try the same model again, with backoff, on a retryable error.
  - **Fallback**: when a model has failed for good, move to the next.
  - **Routing**: choose which model goes first, by priority or by estimated cost.
  - A health tracker cools down a model that keeps failing.
- **Where.** [llm/retry.py](src/orqestra/llm/retry.py), [llm/routing/](src/orqestra/llm/routing/), and `LLM._chat` and `_give_up` in
  [llm/client.py](src/orqestra/llm/client.py).
- **Why.** They answer different questions, and mixing them is how other libraries end up retrying the wrong thing.
  Naming a model always uses exactly that model; routing and fallback only apply when you don't name one.
- **Good.**
  - Every response says which model answered, why it came first (`response.routing.reason`), and every attempt
    (`response.attempts`).
  - Streaming also retries and falls back, but only **before the first word reaches you**, so you never get half
    of one answer glued to half of another.
- **Cost.**
  - Routing by speed and "cheap first, strong if needed" are **Planned**.
  - Cost routing uses estimates (characters per token), so it can misjudge long or unusual prompts.
- **If asked.** "Retries, fallback and model choice are separate settings, and every answer shows which model
  served it and why."

#### 3.10 Typed output with repair

- **What.** `response_format=MyModel` or `output_type=MyModel` returns a validated Pydantic object. When the answer
  doesn't fit, the tool loop and agent send the validation error back to the model a limited number of times.
- **Good.** You get typed data, not text to parse. The failed answer stays on the error (`exc.response`), so you
  don't pay for it twice.
- **Cost.** Repair in plain `llm.chat` is **Planned**; today it exists only in `ToolLoop` and `Agent`. Each repair
  is another paid call.

### Tools and safety

#### 3.11 Tools from plain Python functions

- **What.** `@oq.tool` reads a function's type hints and docstring to build the schema the model sees. It also
  holds the tool's *policy*: `timeout`, `retries`, `needs_approval`, `side_effects`, `idempotent`, `check`, `undo`,
  `idempotency_key`, `parallel_safe`, `max_result_chars`, `tags`, `ends_run`.
- **Where.** [tools/decorator.py](src/orqestra/tools/decorator.py), [tools/schema.py](src/orqestra/tools/schema.py).
- **Good.**
  - Writing a tool is writing a function.
  - Safety lives next to the function it protects, in code, not in a prompt the model might ignore.
  - Typed dependencies (`deps`, `ToolContext[Deps]`) reach tools without ever being sent to the model. This is how
    tenant, user and permissions should travel.
- **Cost.**
  - Many options on one decorator. Most users need two or three, but the docstring lists all of them.
  - Schema generation from type hints has edge cases with unusual types. `simplify_schema` and `to_strict_schema`
    exist for that reason.

#### 3.12 Two kinds of tool error

- **What.**
  - **Recoverable** errors (bad arguments, a tool that raised, a timeout, a denial) become error results the model
    can read and fix, with "did you mean ...?" for unknown tool names.
  - **Control** errors (cancellation, budget, deadline, `ToolFatalError`, `ToolOutcomeUnknownError`, approval or
    hook failures) stop the run.
- **Where.** The docstring at the top of [tools/executor.py](src/orqestra/tools/executor.py).
- **Why.** Models are good at fixing a wrong argument. They must never be the ones deciding what to do after "the
  payment may or may not have happened".
- **Good.** Runs recover from ordinary mistakes but stop on anything dangerous.
- **Cost.** A tool author has to know the difference (raise `ToolError` for "declined", `ToolFatalError` for "stop
  everything"). The docs must teach it.

#### 3.13 Never do a risky action twice (the core of Orqestra)

- **What.** A tool marked `side_effects=True` (payment, message, write) runs under stricter rules
  (`_run_side_effect` in [tools/executor.py](src/orqestra/tools/executor.py), and [tools/effects.py](src/orqestra/tools/effects.py)):
  1. **Claim first.** Before it runs, the call is claimed in an `IdempotencyStore` under an idempotency key. The key
     stays the same after a crash or a resume. You can make it a business key, such as one refund per order.
  2. **Already done?** A key that already completed returns its **first result without running again**. A key
     another run is still working on is refused.
  3. **No automatic retry,** unless the tool is also declared `idempotent`.
  4. **Failures are judged by certainty.** `certainly_not_done(exc)` is true only if:
     - the arguments were refused before the function ran;
     - the request never left (no connection, DNS failure, refused connection);
     - the server answered 4xx (but not 408, 409 or 425);
     - or the tool itself raised `ToolError` on purpose.

     Timeouts, dropped connections, 5xx answers and unexpected exceptions are **"maybe happened"**.
  5. **"Maybe" is checked, never guessed.** The tool's `check` function returns `Outcome.done`, `not_done` or
     `unknown`. `done` gives the result; `not_done` allows one more attempt with the same key; `unknown` (or no
     check) raises `ToolOutcomeUnknownError` and stops the run. The model is never told "it failed" when it might
     have succeeded.
  6. **Undo.** Completed effects are recorded on the run. `ToolLoop(undo_on_failure=True)` reverses them newest
     first with each tool's `undo`. A failed undo raises `CompensationError`.
- **Why.** The classic failure is: a payment times out, the model hears "error", and it tries again. The customer
  is charged twice. That is the failure this SDK exists to prevent.
- **Good.**
  - It is tested hard. `tests/unit/tools/test_never_twice.py` interrupts 4 × 1,000 payments in memory, 200 on
    SQLite, and kills 3 real processes with `os._exit`. No one was charged twice, and with a check function every
    run ended charged exactly once (`SCOPE.md`, 2026-12-18).
  - It uses the same ideas payment companies use: idempotency keys, reconciliation, compensation.
- **Cost.**
  - **The store must be durable and shared for the guarantee to hold across crashes.** The default store is in
    memory. After a crash, an in-memory store remembers nothing, so the guarantee holds only if you pass
    `SQLiteIdempotencyStore` (one machine) or, later, a Redis or Postgres store (several machines: **Planned**).
    The safe path is opt-in. To soften that, the first side-effecting tool that runs on the *default* in-memory store
    logs a warning (once per process) naming `SQLiteIdempotencyStore`. Passing `InMemoryIdempotencyStore()`
    yourself accepts the risk and silences it.
  - **`IdempotencyStore` and `BudgetStore` are synchronous, thread-safe interfaces; async code calls them in a
    worker thread.** Decided before 0.1.0: the protocols stay sync, so `Budget` keeps plain properties
    (`budget.cost_usd`) and sync code needs no event loop. Every async caller (`LLM`, `ToolExecutor`, paid tools, the
    agent loop) goes through `RunContext.areserve`, `arecord_usage`, `acheck`, `BudgetHold.asettle` /
    `arelease` and `call_store`. These run a store that does I/O in `asyncio.to_thread`, and call the in-memory
    stores directly. A Redis or Postgres store therefore never blocks the loop; it must be thread-safe. Cost: one
    thread hop per budget or idempotency operation on an I/O store.
  - The "claim lease" (default 300 seconds, `ToolExecutor(claim_lease=...)`) is a time window. While it lasts,
    another run's unfinished claim is refused. After it, the other run asks the `check` function, so a payment slower
    than the lease is checked rather than repeated, but only if a check exists. Review the value for slow providers.
  - `check` functions are only as good as the payment provider's lookup API.
- **If asked.** "A risky action is claimed before it runs and is never retried blindly. If we can't be sure it
  failed, we ask the provider whether it happened, and if they can't say, the run stops and reports 'unknown'
  rather than trying again. We killed thousands of payments mid-flight in tests and none was charged twice."

#### 3.14 Budgets: reserve before, settle after

- **What.**
  1. Before each model call, the worst-case cost is reserved.
  2. A call without `max_tokens` is capped to what the budget can still pay.
  3. After the call, the real usage settles the reservation.
  4. Tool calls are counted atomically.
  5. Budgets can be shared by many workers through a `BudgetStore`; holds left by a crashed worker expire.
- **Where.** `Budget` and `BudgetHold` in [core/context.py](src/orqestra/core/context.py), and `llm/budgeting.py`.
- **Why.** Checking the budget *after* a call lets 500 parallel calls all pass the check and then overspend.
  Reserving first prevents that.
- **Good.** Proven: 500 calls at once against a $5 budget stayed at or under $5, and four processes sharing one SQLite
  budget spent exactly its limit (`tests/unit/core/test_budget_reservations.py`).
- **Cost.**
  - Worst-case reservations are pessimistic: near the limit, calls are refused that would have fitted.
  - Redis `BudgetStore` (several machines), tool costs and local-currency budgets (NGN, KES, GHS, ZAR) are
    **Planned**.
  - The sync interface problem from 3.13 applies here too.

### Agents

#### 3.15 An agent is configuration; a run is a series of tool loops

- **What.**
  - An `Agent` holds a model, instructions, tools, limits, guardrails, handoffs and memory settings. It keeps no
    per-run state, so one agent serves many runs at once.
  - A run is a series of **segments**: each segment is one agent working through a `ToolLoop`. A **handoff** is a
    tool the model calls; it ends the segment and the next agent continues with the conversation.
  - `agent.as_tool()` lets one agent ask another and keep control.
- **Where.** [agents/agent.py](src/orqestra/agents/agent.py), [agents/loop.py](src/orqestra/agents/loop.py).
- **Why.** Every rule of the tool loop and executor (budgets, guards, approvals, never twice) applies to agents
  unchanged, because an agent *is* a tool loop with extras. No second engine.
- **Good.**
  - Small concept count.
  - Typed output and typed dependencies.
  - Limits on handing back and forth, so two agents can't ping-pong forever.
  - Checked live on 2026-12-18: one agent definition, unchanged, ran on OpenAI, Gemini and Together models with an
    MCP tool and a handoff (`SCOPE.md`, step 3 gate).
- **Cost.**
  - **No graphs or flows yet.** LangGraph's main strength (explicit graphs with branches, loops, parallel steps and
    subgraphs) has no equivalent here. The `flows/` package is empty files. Teams that want explicit control flow
    will pick LangGraph today.
  - Planning, files and skills for "deep agents" are **Planned**.
- **If asked.** "An agent is a tool loop with memory, guardrails and handoffs, so every safety rule applies to it
  automatically. Explicit graphs are the next layer on top."

#### 3.16 Durable runs by checkpoint per round

- **What.**
  - With a `checkpointer`, the run is saved as JSON after every round (model call plus its tools).
  - `agent.resume(run_id)` continues after a crash.
  - A tool that needs approval, with no one to answer, **pauses** the run (`result.paused`) instead of holding the
    process open. `agent.resume(run_id, approvals={...})` continues from any process, even days later.
- **Where.** [agents/durable.py](src/orqestra/agents/durable.py), and `SQLiteCheckpointer` and `InMemoryCheckpointer` in `oq.stores`.
- **Why.** A refund waiting for a manager can't keep a process alive for three days.
- **Good.**
  - Simple, inspectable JSON state.
  - Combined with the idempotency store, a resumed run doesn't repeat a payment. Tested offline, including a crash
    between saves.
- **Cost.**
  - **Granularity is a round.** After a crash, the model call of the interrupted round runs again and is paid
    again. Workflow engines like Temporal record each step's result and never repeat one.
  - Only SQLite and memory checkpointers; Postgres is **Planned**.
  - Replay and fork from any step: **Planned**.
  - **Partly:** not yet checked live with a real model, and no real three-day wait.
  - A resumed run's trace gets a **second root span** instead of joining the original trace (seen in the UI on
    2026-12-19). Not fixed yet.
- **If asked.** "Runs save after every round and can pause for a human for days, then continue in another process
  without repeating a payment. Replay and fork are next."

#### 3.17 Sessions with optimistic concurrency

- **What.** `session="customer-42"` loads the conversation before a run and appends to it after. Appending passes
  `expected_version`; if someone else wrote first, `SessionConflictError` is raised instead of silently losing
  messages. Stores exist for memory, SQLite, Postgres and Redis, all passing one shared contract test suite.
  `History(...)` trims what the model sees, with summaries for long conversations.
- **Good.** Safe under concurrent writes, tested against real Postgres and Redis.
- **Cost.**
  - Long-term memory across conversations (facts about a user) is **Planned**; the `memory/` package is empty
    files.
  - Summaries are model calls: they cost money and can drop details.

### Observability

#### 3.18 Traces are built from events, stored locally, shown offline

- **What.**
  - `oq.observability.trace(agent)` attaches a `Tracer` to the agent's event bus. A `SpanBuilder` turns events into
    spans (agent → model call → tool call, nested exactly), and a background queue writes them to sinks: SQLite by
    default (`~/.orqestra/orqestra.db`), or OpenTelemetry (OTLP) for LangSmith, Arize or Phoenix.
  - Spans are written **when they open** as well as when they end, so a running trace shows up live.
  - `orqestra ui` serves a local web page, standard library only: projects, traces, sessions, cost, and a trace
    drawer with tree, timeline and agent graph.
- **Where.**
  - [observability/tracer.py](src/orqestra/observability/tracer.py), [spans.py](src/orqestra/observability/spans.py), [queue.py](src/orqestra/observability/queue.py), [exporters/sqlite.py](src/orqestra/observability/exporters/sqlite.py)
  - [ui/server.py](src/orqestra/ui/server.py), [ui/views.py](src/orqestra/ui/views.py), [ui/static/index.html](src/orqestra/ui/static/index.html)
- **Why.** "Local first": full traces on a laptop, offline, with no account. That matters on slow connections, and
  it means no customer data leaves the machine by default.
- **Good.**
  - Zero setup.
  - Secrets are masked by key name and by shape before storing.
  - Exporting to OpenTelemetry means no lock-in.
  - A slow or failing exporter drops spans and counts them; it never slows the run.
- **Cost.**
  - Full content (prompts, answers, tool arguments) is kept by default only in development, with every sink on the
    machine. In production, or with a remote OTLP backend, the default is `"metadata"`. When `capture="full"` is
    chosen, content can include customers' names, phone numbers and account details, stored **unencrypted** in a
    local SQLite file: a data-protection risk (Nigeria's NDPA, Kenya's DPA). A personal-data redaction pass is not
    built; the full secrets and personal-data audit is an unchecked item in `SCOPE.md`.
  - SQLite is one machine. A team or production trace store is a hosted product (**Planned**).
  - OTLP presets are tested offline only; nothing has been sent to LangSmith, Arize or Phoenix yet (**Partly**).
  - The UI is one 1,144-line HTML file with inline JavaScript and no build step. That's fast to ship and easy to
    package, but hard to grow. A larger UI will need components and tests.
  - Evaluators, datasets and monitors: **Planned** (the `evaluation/` package is one empty file).
- **If asked.** "Tracing is on your laptop by default, no account. Every model and tool call is in a span you can
  open in a local UI, and the same spans can go to any OpenTelemetry tool."

#### 3.19 Guardrails and hooks

- **What.** Hooks run around model and tool calls (`llm.before`, `llm.after`, `llm.error`, `tool.before`,
  `tool.after`, `tool.error`, run start and end). Input and output guardrails run on agents, and on every path to a
  model.
- **Good.**
  - One extension point covers caching, redaction, guardrails and custom logging.
  - A gap where plain calls skipped input guardrails was found and fixed on 2026-12-17.
- **Cost.** **No ready-made guardrails exist.** The `guardrails/` package is empty files: no PII detector, no prompt
  injection classifier, no BVN or NIN guard. You get the mechanism, not the content.

### Packaging and quality

#### 3.20 A small public API in two levels

- **What.**
  - 49 everyday names at the top (`oq.LLM`, `oq.Agent`, `oq.tool`, ...). Everything else lives in modules (`oq.errors`,
    `oq.tools`, `oq.mcp`, ...).
  - The module files are generated by `scripts/sync_exports.py`, and CI checks they're in sync.
  - Names that moved still work, with a warning saying where they went and that the old place stops working in 0.2.
  - `docs/api.md` is generated from the same source.
- **Good.**
  - Easy to learn: autocomplete on `oq.` shows what matters.
  - Moving a name is safe and announced.
- **Cost.**
  - About 700 public names is a large surface for a 0.1 library. Every one becomes a promise after the first
    release.
  - Error types and protocols for features that don't exist yet (`ChunkingError`, `FlowError`, `VectorStore`,
    `Reranker` ...) were removed before 0.1.0; they come back with their feature. Using an old name raises an
    `AttributeError` that says why. `oq.llm` exports only the client and its streams; everything else lives in
    its public module.
- **If asked.** "Fifty everyday names, everything else grouped by purpose, generated and checked in CI so docs and
  code can't drift."

#### 3.21 Lean base install, everything heavy as an extra

- **What.** The base install is HTTP, Pydantic and YAML (plus `rich`, certificates and system TLS). Postgres, Redis
  and Hugging Face are extras.
- **Why.** Fast installs on slow connections, and fewer conflicts with the user's own dependencies.
- **Cost.**
  - `rich` in the base install is debatable: it is only needed for console output.
  - Some empty extras (`openai = []`) exist only so the install instruction stays stable.

#### 3.22 Testing: fakes first, live checks recorded

- **What.**
  - `FakeProvider` follows a script (answers, errors, delays) so tests need no network, key or money. `FakeClock`
    makes timeouts instant.
  - The conformance suite runs the same scenarios against every provider adapter.
  - Cassettes are recorded responses.
  - Contract suites run every store against real Postgres and Redis when available.
  - Proof tests cover "never twice" and budgets.
  - Live checks are recorded with date and cost in `SCOPE.md`.
- **Good.**
  - Fast, deterministic tests.
  - Failure paths are tested, not just success.
  - CI on three operating systems.
- **Cost.**
  - Fakes test what we *think* providers do. Only live checks catch what they *actually* do, and those are manual
    and occasional.
  - No load tests, no long-running soak tests, no fuzzing of provider responses.
  - 1,408 test functions take about 3 minutes on Linux and about 6 on Windows.

#### 3.23 MCP and the toolkit

- **What.**
  - The MCP client speaks the 2026-07-28 revision (stateless, no handshake) and falls back to the older
    `initialize` handshake.
  - The toolkit gives ready-made tools. Content from outside (web pages, search results) is **marked untrusted**
    for the model. Paid search calls count toward the run budget.
  - `run_python` runs code in a locked-down Docker container: no network, read-only, non-root, with memory, CPU,
    process and time limits.
- **Good.**
  - Thousands of existing MCP tools work.
  - Outside content can't quietly grant permissions.
  - The sandbox is reasonably strict and was checked live on 2026-12-18.
- **Cost.**
  - MCP: one third-party server was run live (`mcp-server-time`); a real 2026-07-28 server has not been run yet.
    Multi-round-trip requests (`input_required`) are refused.
  - The sandbox needs Docker, which many laptops and cheap servers lack.
  - Each toolkit tool is one more outside API to keep working (DuckDuckGo refusals and arXiv rate limits have
    already happened in live runs).

---

## 4. Weaknesses across the codebase

These cut across the sections above. The first four were fixed in the pre-0.1.0 hardening pass.

1. **Placeholder packages** (`memory/`, `flows/`, `evaluation/`, `guardrails/`, `runtime/`, `gateway/`,
   `cloud/`, `finetuning/`, `browser/`, `computer/`, `integrations/`, parts of `ui/` and `cli/`, three provider
   folders). *Fixed for 0.1.0:* importing one raises `ModuleNotBuiltError` (an `ImportError`) that names its
   ROADMAP stage, and `tests/unit/core/test_planned_modules.py` fails if any module is silently empty. The empty
   submodules inside them are still tracked.
2. **Public names for unbuilt features** (3.20). *Fixed for 0.1.0:* removed (see 3.20).
3. **Sync store interfaces** (3.13, 3.14). *Decided for 0.1.0:* sync and thread-safe, called off the event loop.
4. **Layer check** (3.1). *Fixed:* `scripts/check_layers.py` runs in CI.
5. **Very large files.** `core/errors.py` (2,826 lines), `core/events.py` (1,876), `core/types.py` (1,448),
   `core/settings.py` (1,286), `core/context.py` (1,194). They are coherent, but hard for a newcomer. Splitting each
   into a small package with the same public names would help contributors.
6. **The safe path is opt-in.** Durable idempotency and budget stores must be passed explicitly. In-memory defaults
   are right for trying things, wrong for production. The default idempotency store now warns once; a production
   checklist is still missing.
7. **Personal data in traces** (3.18). The default is now `"metadata"` outside development; no redaction pass for
   personal data yet.
8. **Bus factor of one, and code you didn't write by hand.** About 44,000 lines, mostly written in AI-assisted
   sessions, with one maintainer. The tests protect behaviour, but only understanding protects design. Section 7 is a
   plan for that.
9. **Nothing proven at scale.** No production users, no load tests, no long soak runs, and the durable runs haven't
   been checked live with a model.
10. **Upkeep that never ends:** provider adapters (3.7) and the price catalog (3.8). Budget time for it every month.

---

## 5. How it compares

From each project's official documentation as read on 2026-12-17 (links in `SCOPE.md`, References). These projects
move fast, so recheck before quoting this to anyone.

| Area | Orqestra (2026-12-19) | LangGraph / LangChain | Pydantic AI |
|---|---|---|---|
| Model providers | Many, through its own HTTP adapters | Very many, through integration packages | Many, through provider SDKs |
| Typed output and deps | Yes | Yes | Yes (a core strength) |
| Explicit graphs and flows | **Planned** | Yes (its core strength) | Graph library available |
| Durable execution | Checkpoint per round, pause and resume (**Partly**) | Checkpointers, time travel, functional API | Through Temporal and DBOS integrations |
| Never-twice side effects, reconciliation, undo | **Yes, tested with crash proofs** | Left to the developer | Left to the developer |
| Budgets reserved before each call | **Yes, tested with 500 parallel calls** | Not built in | Usage limits |
| Local tracing without an account | Yes (SQLite plus local UI) | LangSmith (hosted); OpenTelemetry possible | Logfire (hosted); OpenTelemetry |
| RAG and knowledge | **Yes**: five stores, hybrid search, filters, tenants, search as a tool; no rerankers yet | Yes, very wide | Limited |
| Evaluations | **Planned** | Yes (LangSmith) | Yes (pydantic-evals) |
| Community, users, integrations | None yet | Very large | Large |
| African payments, channels, languages | **Planned** (the intended difference) | No | No |

**The honest reading:**

- Orqestra is **ahead** on money safety: never twice, reconciliation, undo, strict budgets, unknown kept as unknown.
- It is **level** on the basics: providers, tools, agents, typed output, MCP, local tracing.
- It is **behind** on graphs, evals, ecosystem and proof at scale, and on RAG breadth (rerankers, more stores, more file kinds).
- The African features that would make it distinctive are not built yet.

---

## 6. Questions you will be asked, and honest answers

**"Why not just use LangGraph or Pydantic AI?"**
> If you need explicit graphs, or many RAG integrations, today, use them. Choose Orqestra when an agent touches money or real-world
> actions: it never repeats a risky action, holds budgets under concurrency, reports unknown outcomes as unknown,
> and traces everything locally without an account.

**"Why write your own provider adapters?"**
> Small install, and identical failure behaviour across providers. The cost is keeping up with API changes, which a
> conformance suite per provider checks.

**"What happens if the process dies in the middle of a payment?"**
> The call was claimed in a durable store before it ran. On resume, the store either has the first result (returned,
> not repeated) or shows an unfinished claim. Then the tool's check function asks the payment provider whether it
> happened. If no one can tell, the run stops as "outcome unknown" for a person to resolve. It never retries blindly.
> (True when a durable idempotency store is configured; the default in-memory store doesn't survive a crash.)

**"Can it run on several servers?"**
> Sessions can (Postgres and Redis stores exist). Idempotency, budgets and checkpoints currently use SQLite, so one
> machine. Redis and Postgres versions are next.

**"Is customer data safe?"**
> Keys are masked everywhere. Traces stay on your machine by default. But full prompts and answers are stored by
> default, so for production either use metadata-only capture or add personal-data redaction. A full audit is still
> to do.

**"How do you know it works?"**
> About 2,950 tests on three operating systems, crash tests that interrupt thousands of payments, a 500-call budget
> race, and recorded live checks on OpenAI, Gemini and Together models with dates and costs. What isn't proven yet:
> production traffic, long-running durability with a live model, and scale.

**"Who maintains it?"**
> Today, one person. That's the biggest risk, and it shrinks with contributors and design partners.

**"Does it do RAG?"**
> Yes: `orqestra.knowledge`, with in-memory, SQLite, FAISS, Qdrant and Chroma stores, one filter language and one
> conformance kit for all of them, hybrid search, tenants from the run context, and search as an agent tool. Rerankers,
> OCR and more stores are planned. Qdrant and Chroma are tested in their local modes, not yet against servers.

---

## 7. Learning the code in a week

About two hours a day. Read the file, then break something on purpose and run its tests to see what catches it.

| Day | Read | Then try |
|---|---|---|
| 1 | `README.md`, `ARCHITECTURE.md`, `SCOPE.md`, then [core/messages.py](src/orqestra/core/messages.py) and [core/blocks.py](src/orqestra/core/blocks.py) | Build a conversation with an image and a tool call; dump it to a dict and load it back. |
| 2 | [core/context.py](src/orqestra/core/context.py) (`RunContext`, `Budget`), [core/events.py](src/orqestra/core/events.py) (`EventBus` only) | With `FakeProvider`, run a call under a $0.001 budget and watch the events with `bus.record()`. |
| 3 | [llm/client.py](src/orqestra/llm/client.py) top to bottom, then [llm/retry.py](src/orqestra/llm/retry.py) and [llm/routing/router.py](src/orqestra/llm/routing/router.py) | Script `FakeProvider` to fail twice then succeed; read `response.attempts`. Add a second model and watch fallback. |
| 4 | One adapter end to end: [llm/providers/_base/openai_style.py](src/orqestra/llm/providers/_base/openai_style.py), then [anthropic/translate.py](src/orqestra/llm/providers/anthropic/translate.py) | Find where an HTTP 429 becomes `RateLimitError` and where `Retry-After` is read. |
| 5 | [tools/decorator.py](src/orqestra/tools/decorator.py), [tools/executor.py](src/orqestra/tools/executor.py) (especially `_run_side_effect`), [tools/effects.py](src/orqestra/tools/effects.py) | Read `tests/unit/tools/test_never_twice.py`. Change `certainly_not_done` to treat timeouts as "not done" and watch the tests fail. That failure is the whole point of the SDK. |
| 6 | [tools/loop.py](src/orqestra/tools/loop.py), [agents/loop.py](src/orqestra/agents/loop.py), [agents/durable.py](src/orqestra/agents/durable.py) | Build two agents with a handoff and a tool that needs approval. Let it pause, then resume it in a new Python process. |
| 7 | [observability/tracer.py](src/orqestra/observability/tracer.py), [spans.py](src/orqestra/observability/spans.py), [ui/views.py](src/orqestra/ui/views.py) | Trace the day-6 run, open `orqestra ui`, and match each span to the event that made it. |

At the end of the week, you should be able to explain section 2 from memory and answer every question in section 6
without notes.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **Adapter** | The code that translates between Orqestra's neutral request and one provider's HTTP API. |
| **Async / sync** | Async code can wait for many network calls at once (`await`). Sync code waits for one at a time. |
| **Budget hold / reservation** | Money set aside before a call and settled with the real cost after it. |
| **Capability check** | Refusing a request the model can't serve, before sending it. |
| **Checkpoint** | A saved copy of a run's state, used to resume it. |
| **Claim lease** | How long a claimed action counts as "in progress" before another run may check it. |
| **Compensation / undo** | An action that reverses an earlier one, such as a refund for a charge. |
| **Conformance suite** | The same tests run against every provider adapter. |
| **Event bus** | Where every event is published; listeners such as the tracer subscribe to it. |
| **Fallback** | Moving to another model after one has failed for good. |
| **Handoff** | One agent passing the conversation to another. |
| **Idempotency key** | A unique id for an action, so the same action is recognised and not done twice. |
| **MCP** | Model Context Protocol: a standard way for tools and data sources to talk to AI applications. |
| **OTLP / OpenTelemetry** | An open standard for traces, which many observability tools accept. |
| **Protocol (Python)** | An interface: the methods a class must have, without inheriting from anything. |
| **Reconciliation / check** | Asking the outside system whether an uncertain action actually happened. |
| **Routing** | Choosing which model to try first. |
| **Segment** | One agent's part of a run, between handoffs. |
| **Side effect** | A change outside the program: a payment, a message, a database write. |
| **Span** | One timed step in a trace (an agent, a model call, a tool call), nested inside its parent. |
| **Structured / typed output** | A model's answer parsed and validated into a Pydantic object. |
| **Trace** | All the spans of one run, as a tree. |
