# Orqestra tracing and the client: how it will be configured and used

**Full structures, arguments, return types, store schema and wire format: `TRACING_REFERENCE.md`. This file is the how-to; that one is the specification.**

**Using Orqestra to watch agents built with other frameworks (Claude Agent SDK, OpenAI Agents SDK, LangGraph, smolagents, CrewAI): `FRAMEWORK_INTEGRATIONS.md`. Later layer; the local trace page and the cloud read the same spans.**

**Status: design target. None of `oq.Client`, `oq.Tracing`, `oq.exporters`, the span store or the cloud exporter exists yet.** This file shows the code as it should work when Stage 5.1 (tracing) is done, and it is the contract behind the local trace page and the cloud (`CLOUD_ARCHITECTURE.md`). Names marked (?) are guesses to confirm before building.

What exists today (built and checked earlier): `oq.LLM(...)` and `achat`, `ChatResponse` (with `usage`, `cost_usd`, `attempts`, `routing`), `RunContext`, `Budget`, the `EventBus`, `EventLog` and `HookManager` in `orqestra/core`. Tracing builds on those: **an exporter is a subscriber to the event bus**, so nothing about how `LLM` works changes. Model strings use the form that already exists: `"provider:model"` (for example `"openai:gpt-4o-mini"`).

Everything below is additive. `oq.LLM("openai:gpt-4o-mini").chat("hi")` keeps working exactly as it does today.

**Document set** (read in this order): `ROADMAP.md` (what and when) · `TOOLKIT_USAGE.md` (toolkit and Agent signature, naming) · `HARNESS_USAGE.md` (deep-agent harness) · `TRACING_USAGE.md` (client, traces, local and cloud, how to use) · `TRACING_REFERENCE.md` (every type, argument, store schema, wire format) · `CLOUD_ARCHITECTURE.md` (cloud design) · `HARDENING.md` (what must be tested before each gate). Where two files disagree, `ROADMAP.md` wins and the other file gets fixed.

---

## 1. The one rule: local and cloud are the same client

`oq.Client` (also importable as `oq.OrqestraClient`, same class, (?)) is the single object that holds configuration for tracing and for every other platform feature. With no account it works against the local machine. With an API key the same code talks to Orqestra Cloud. Methods have the same names in both; a method that only exists in the cloud raises a clear `CloudRequired` error in local mode, never fails silently.

```python
import orqestra as oq

client = oq.Client()                              # local: traces in ~/.orqestra/traces.db, no account, offline
client = oq.Client(api_key="oq_live_...")         # cloud: same code, same page, plus teams and analysis
client = oq.Client()                              # also cloud, if ORQESTRA_API_KEY is in the environment
```

The roadmap's `oq.Cloud()` stays as a shortcut for `oq.Client(mode="cloud")` (reads `ORQESTRA_API_KEY`, fails at startup if it is missing).

---

## 2. Zero configuration

```python
import orqestra as oq

llm = oq.LLM("openai:gpt-4o-mini")
r = llm.chat("Name three Lagos food markets.")

print(r.text)
print(r.trace_id)          # (?) new field on ChatResponse, additive
```

```bash
orq ui                      # opens the local trace page on http://localhost:7860 (?)
```

Default behaviour (proposal, open question 1 at the end):

- Local tracing is **on** by default, written to a local SQLite file, nothing leaves the machine.
- Prompt and output text is stored (`capture="full"`) because the file is yours. Redaction of keys always applies.
- Turn it off with `ORQESTRA_TRACING=off`, or `oq.Client(tracing="off")`.

---

## 3. Configure tracing in code

```python
client = oq.Client(
    project="support-prod",                 # groups traces; a folder in the UI
    environment="production",               # dev | staging | production | any string
    tracing=oq.Tracing(
        exporters=["local"],                # "local" | "cloud" | list of exporter objects (section 5)
        capture="full",                     # "full" | "metadata" | "none"  (section 6)
        sample_rate=1.0,                    # 0.0 to 1.0, decided once per trace
        always_keep=["errors", "slow", "approvals"],   # never sampled out
        redact=oq.Redact(
            keys=["authorization", "api_key", "password"],
            patterns=[r"sk-[A-Za-z0-9]{20,}"],          # your own patterns
        ),
        max_payload_chars=20_000,           # longer prompts and outputs are cut, with a marker and the full size recorded
    ),
)

llm = oq.LLM("openai:gpt-4o-mini", client=client)      # (?) client= is a new optional argument
r = llm.chat("Hello")
```

Use one client for a whole program. To avoid passing it everywhere, set a default once:

```python
oq.set_default_client(client)      # (?) every LLM and Agent created afterwards uses it
```

---

## 4. A plain LLM call, with names, tags and sessions

`oq.RunConfig` (the same object used by `agent.invoke(...)`, see `TOOLKIT_USAGE.md` section 24.2) works on LLM calls:

```python
cfg = oq.RunConfig(
    name="whatsapp-reply",                  # shown as the trace name
    tags=["prod", "whatsapp"],
    metadata={"channel": "whatsapp", "shop": "mama-put"},
    session="user-42",                      # groups traces into a session in the UI
    user="usr_4821",                        # who it was for (from your app, never from the model)
)

r = llm.chat("Where is my order 5521?", config=cfg)
r = await llm.achat("Where is my order 5521?", config=cfg)
```

What lands in the trace for that one call: model and provider, routing decision and why, every attempt (retries and fallbacks with their errors), tokens (including cache read and write), cost (or "unknown" if a price is missing), latency and time to first token for streams, finish reason, and the messages (as the `capture` setting allows).

---

## 5. Where traces go: exporters

Exporters are ordinary objects. A client can have several.

```python
from orqestra import exporters as ex

client = oq.Client(
    tracing=oq.Tracing(exporters=[
        ex.local(path="~/.orqestra/traces.db"),                      # default, always safe
        ex.orqestra_cloud(api_key="${ORQESTRA_API_KEY}"),            # our cloud (same schema)
        ex.otlp(endpoint="https://otel.example.com:4318",            # any OpenTelemetry backend
                headers={"authorization": "Bearer ${OTEL_TOKEN}"},
                attributes="otel_genai"),                            # or "openinference" for Arize and Phoenix
        ex.langfuse(public_key="${LANGFUSE_PUBLIC_KEY}", secret_key="${LANGFUSE_SECRET_KEY}"),
        ex.langsmith(api_key="${LANGSMITH_API_KEY}"),
        ex.console(),                                                # print spans while developing
    ]),
)
```

Shorthands:

```python
oq.Client(tracing="local")            # same as exporters=[ex.local()]
oq.Client(tracing="cloud")            # cloud only (needs a key)
oq.Client(tracing="both")             # local plus cloud, the usual production setup
oq.Client(tracing="off")
```

Rules (all enforced and tested, `HARDENING.md` sections D and H):

- Redaction runs **before** any exporter sees a span. Secrets never reach an exporter, including your own.
- Exporters never raise into your code and never slow a run. Each has its own bounded queue and background thread. A full queue drops the oldest spans and counts the drops.
- The local store is written first and is the reference copy. A failing cloud exporter cannot affect it.
- Cloud sends are batched, compressed, retried with backoff, and carry an idempotency key, so a retry never duplicates a span (`CLOUD_ARCHITECTURE.md` section 5).
- Writing your own exporter means implementing one small protocol (`export(spans)`, `flush()`, `shutdown()`), (?) names.

---

## 6. What is captured: privacy modes

```python
oq.Tracing(capture="full")        # prompts, outputs, tool arguments and results stored
oq.Tracing(capture="metadata")    # names, timings, tokens, cost, routing, status; no text at all
oq.Tracing(capture="none")        # only counters (calls, errors, cost); nothing identifying
```

Set it globally and override for sensitive routes:

```python
@oq.tool(trace_capture="metadata")          # (?) per tool: arguments and results are not stored
async def lookup_bvn(number: str) -> dict: ...

r = llm.chat(messages, config=oq.RunConfig(capture="metadata"))     # per call
```

In the trace page, a span whose content was not stored says "Content not stored (capture mode: metadata)" instead of showing nothing. Fields removed by redaction show as "redacted before storage". The page never guesses.

Cloud projects can enforce a minimum privacy mode that the SDK cannot loosen.

---

## 7. An agent call (same configuration, more spans)

```python
agent = oq.Agent(
    name="support",
    llm=llm,
    tools=[lookup_order, refund],
    handoffs=[refunds_agent],
    client=client,                                       # (?) optional; falls back to the default client
)

r = agent.invoke(
    "My order 5521 arrived cracked.",
    config=oq.RunConfig(name="support-chat", session="user-42", user="usr_4821", tags=["prod"]),
)
print(r.text, r.cost_usd, r.trace_id)
```

Spans the agent writes without any extra code: the agent run (root), each guardrail check, each model call (with routing and attempts), each tool call, retrievers, handoffs (with the typed payload), subagent runs, approval waits (who, how long, decision), context events (offload and compaction), and the checkpoint written at each step. They form exactly the tree shown on the trace page.

Streaming works the same way:

```python
for ev in agent.stream("...", mode="events"):
    print(ev.type, ev.span_id)            # each event carries the span it belongs to
```

---

## 8. Your own code inside a trace

Anything that is not an Orqestra call can still appear in the tree:

```python
@client.trace(kind="tool", name="load_customer")       # (?) decorator
async def load_customer(customer_id: str) -> dict:
    ...

with client.span("rank_candidates", kind="agent", metadata={"n": len(items)}) as sp:   # (?)
    ranked = rank(items)
    sp.set_output({"top": ranked[:3]})
```

Spans started inside a traced function become children of the active span automatically (context propagation works across `await` and threads started with `oq.copy_context()`).

---

## 9. Scores, feedback and datasets

Same calls locally and in the cloud:

```python
client.scores.add(trace_id=r.trace_id, name="helpful", value=1, comment="Customer said thanks")
client.scores.add(trace_id=r.trace_id, span_id=span_id, name="grounded", value=0.94, source="judge")

client.datasets.add_from_trace(dataset="refunds-regression", trace_id=r.trace_id)   # cloud only; local raises CloudRequired
```

Local mode keeps scores in the same SQLite file and shows them in the Feedback tab. The Cloud adds reviewers, labeling queues and online evaluators on top of the same score records.

---

## 10. Reading traces back (same API, local or cloud)

```python
for t in client.traces.list(limit=20, filter={"tags": ["prod"], "min_cost_usd": 0.01, "status": "error"}):
    print(t.id, t.name, t.latency_s, t.cost_usd)

trace = client.traces.get("tr_8f2a41c7...")
for s in trace.spans:
    print(s.kind, s.name, s.duration_ms, s.cost_usd)

trace.to_json()                         # the same JSON the trace page's "Copy as JSON" gives
oq.Client().traces.import_file("trace.json")     # open a shared trace in your local page (?)
```

Local mode reads SQLite; cloud mode calls the query API. The returned objects are identical, so analysis scripts run against either.

---

## 11. Flushing, shutdown and serverless

Spans are sent in the background. Programs that exit quickly should flush:

```python
with oq.Client(tracing="both") as client:        # flushes and shuts exporters down on exit
    ...

client.flush(timeout=5)                           # blocks up to 5 s; returns what could not be sent
```

- A normal process flushes automatically at exit (bounded to a few seconds).
- In serverless handlers, call `client.flush()` before returning.
- `client.health()` returns each exporter's state: queued, sent, dropped, last error, last success.

---

## 12. Configuration file and environment

Same settings, no code. In `orqestra.yaml` (or next to `llm:` in `llm.yml`), using `${ENV}` references so secrets stay out of files:

```yaml
observe:
  project: support-prod
  environment: production
  capture: full                      # full | metadata | none
  sample_rate: 1.0
  always_keep: [errors, slow, approvals]
  max_payload_chars: 20000
  redact:
    keys: [authorization, api_key, password]
    patterns:
      - "sk-[A-Za-z0-9]{20,}"
  exporters:
    - local
    - orqestra_cloud:
        api_key: ${ORQESTRA_API_KEY}
    - otlp:
        endpoint: https://otel.example.com:4318
        headers:
          authorization: Bearer ${OTEL_TOKEN}
        attributes: openinference    # or otel_genai
```

Environment variables:

| Variable | Meaning |
|---|---|
| `ORQESTRA_API_KEY` | cloud key; its presence turns the cloud exporter on |
| `ORQESTRA_BASE_URL` | cloud URL (self-hosted or a region) |
| `ORQESTRA_PROJECT`, `ORQESTRA_ENVIRONMENT` | grouping labels |
| `ORQESTRA_TRACING` | `local`, `cloud`, `both` or `off` |
| `ORQESTRA_CAPTURE` | `full`, `metadata`, `none` |
| `ORQESTRA_TRACE_SAMPLE_RATE` | 0.0 to 1.0 |
| `ORQESTRA_HOME` | where the local store lives (default `~/.orqestra`) |

**Precedence, highest first:** per-call `RunConfig` (for capture and tags), arguments to `oq.Client(...)`, environment variables, the `observe:` block in the config file, built-in defaults. A project-level minimum privacy mode set in the cloud overrides all of them for stricter settings only.

---

## 13. The same client for the rest of the platform

The client is the single entry point, in local and cloud alike. Features that need the cloud say so:

```python
client.traces.list(...)                 # local or cloud
client.scores.add(...)                  # local or cloud
client.prompts.get("support", label="production")        # local files or cloud registry (Stage 5.3)
client.evals.run(dataset="refunds-regression", agent=agent)   # local runs work; cloud adds online evals

client.datasets.create(...)             # cloud
client.finetune.create(spec)            # cloud (and oq.finetune.run(spec, target="local") for your own GPU)
client.deployments.create("./agent.py", name="support", env="production")   # cloud
client.gateway.base_url                 # cloud: the OpenAI-compatible endpoint; use with any OpenAI client
client.approvals.list(status="pending") # local store, or cloud inbox
```

In local mode a cloud-only call raises, for example:

```
CloudRequired: client.finetune.create needs Orqestra Cloud. Set ORQESTRA_API_KEY, or run locally with oq.finetune.run(spec, target="local").
```

Using the gateway from any OpenAI client:

```python
from openai import OpenAI
oai = OpenAI(base_url=client.gateway.base_url, api_key="oq_live_...")
oai.chat.completions.create(model="agent:support", messages=[{"role": "user", "content": "Hi"}])
```

---

## 14. Testing

Tracing is off in tests unless asked for, so tests stay fast and offline.

```python
from orqestra.testing import capture_traces

async def test_refund_flow():
    with capture_traces() as cap:                  # (?) in-memory exporter
        r = await agent.ainvoke("Refund order 5521, 250 NGN")
    assert cap.spans.kinds() == ["agent", "guardrail", "model", "tool", "handoff", "agent", ...]
    assert cap.trace.total_cost_usd == r.cost_usd
    assert not cap.contains_secret("sk-")          # redaction held
```

The **field-coverage test** (`ROADMAP.md` Stage 5): every field the trace page displays must exist in the spans a mock agent run produces.

---

## 15. What each setting changes in the trace page

| Setting | In the page |
|---|---|
| `project`, `environment` | filters and the breadcrumb |
| `name`, `tags`, `metadata` | trace title, tag chips, Attributes tab |
| `session`, `user` | the session link in the header; Sessions list |
| `capture="metadata"` | Input / Output shows "content not stored" |
| `redact` | redacted fields marked in Attributes |
| `sample_rate`, `always_keep` | which traces exist; errors and approvals are always there |
| exporters | nothing in the page itself; each destination has its own view |
| scores | evals badges in the header; Feedback and Evals tabs |

---

## 16. Rules (summary)

1. One `Client`, same methods locally and in the cloud; cloud-only methods raise `CloudRequired`.
2. Local tracing is on by default, stays on the machine, and works offline.
3. Redaction before every exporter; secrets never reach a trace.
4. Exporters are asynchronous, bounded, never raise, never slow a run.
5. The local store is the reference copy; the cloud receives the same schema.
6. Tenant, user and project come from your application and the client, never from the model.
7. Tracing configuration never changes how an `LLM` or `Agent` behaves, only what is recorded.
8. Everything here is optional: no argument is required, and existing code keeps working.

---

## Open questions

1. Default: local tracing on, with full content captured, or off until enabled, or on with `metadata` only?
2. Class name: `oq.Client` with `oq.OrqestraClient` as an alias, or the reverse? Is `oq.Cloud` kept as a shortcut?
3. `client=` argument name on `LLM` and `Agent`, and `oq.set_default_client`.
4. `oq.RunConfig` on LLM calls (`config=`), or `trace=oq.TraceOptions(...)`.
5. Decorator and context-manager names: `client.trace`, `client.span`; also a module-level `oq.span`?
6. Exporter names and the exporter protocol (`export`, `flush`, `shutdown`).
7. `capture` values and per-tool override name (`trace_capture`).
8. Sampling: decided once per trace at the start (simple), or tail-based (keep errors after the fact; needs buffering)? The doc assumes the first plus `always_keep` for errors seen before the trace ends.
9. Where the local store lives by default on Windows, and whether `ORQESTRA_HOME` is enough.
10. Local UI port and the `orq ui` command name.
