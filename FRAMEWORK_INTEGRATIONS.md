# Orqestra with other agent frameworks: observe, evaluate, then deploy

**Status: design target, written 2026-10-24. Nothing here is built.** It is a later layer: it starts only after local tracing (`TRACING_REFERENCE.md` steps 1 to 8) and cloud observe (`CLOUD_ARCHITECTURE.md` phase 1) work for Orqestra's own agents. Additions only: no existing signature, span field or endpoint changes.

**Goal.** A team can build an agent with the Claude Agent SDK, the OpenAI Agents SDK, LangChain or LangGraph, smolagents or CrewAI, point its telemetry at Orqestra, and then use the same trace page, scores, evals, alerts and cost views as for an Orqestra agent. Later, deploy it on Orqestra Cloud.

**Evidence rules.** **[verified 2026-10-24]** = read in the vendor's own documentation on that date (links in section 12). **[from memory]** = must be checked before we rely on it. Framework tracing is changing quickly (the Claude Agent SDK documents its traces as beta), so every mapping below is data in one table per framework, with a version range and a test, never scattered code.

---

## 1. Principles

1. **Standards first, adapters second.** Accept OpenTelemetry (OTLP) because four of the five frameworks can already emit it. Write a framework adapter only where OTLP cannot reach (the OpenAI Agents SDK uses its own processor interface).
2. **One schema.** Foreign spans are converted into Orqestra's `Span` (`TRACING_REFERENCE.md` 2.2). The trace page, scores, evals and alerts never learn about frameworks; they read spans.
3. **Honest fidelity.** A foreign trace shows what the framework sent, labelled with where it came from and how complete it is. We never invent routing, approvals or cost that the source did not provide.
4. **Privacy is enforced by us, not trusted from the sender.** Capture mode and redaction are applied again on the server for every ingested span, because we do not control the sender's settings.
5. **Telemetry never breaks the user's agent.** Adapters catch every exception, use a bounded queue and never block the run (same rules as our exporters).
6. **No lock-in either way.** Orqestra agents can also export to other platforms (`ex.otlp`); foreign agents can send to Orqestra and anywhere else at once.
7. **No copied code.** We read documented interfaces and write our own mappers.

---

## 2. Support matrix

| Framework | Route | Orqestra-side work | Evidence |
|---|---|---|---|
| Claude Agent SDK | OTLP from the Claude Code process (environment variables) | OTLP ingest + `claude_code.*` mapper | Docs read **[verified]**: traces are beta and need `CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1`; metrics and log events are separate signals; prompts and tool content are off unless opted in |
| OpenAI Agents SDK | Its own tracing processor interface | `OrqestraTraceProcessor` adapter | Docs read **[verified]**: `add_trace_processor()` keeps the default OpenAI exporter, `set_trace_processors()` replaces it; `TracingProcessor` has `on_trace_start`, `on_trace_end`, `on_span_start`, `on_span_end`, `shutdown`, `force_flush`; the span and trace attribute lists were not on the page read, so the field mapping needs the Spans reference before building |
| LangChain and LangGraph | OTLP through LangSmith's OpenTelemetry mode | OTLP ingest + OpenInference or `gen_ai` mapper | Docs read **[verified]**: `langsmith[otel]`, `LANGSMITH_OTEL_ENABLED`, `LANGSMITH_TRACING`, optional `LANGSMITH_OTEL_ONLY`, standard `OTEL_EXPORTER_OTLP_*`; spans whose parent never arrives are dropped by the receiving side; attribute names emitted not read |
| smolagents | OpenInference instrumentor over OTLP | OTLP ingest + OpenInference mapper | Docs read **[verified]**: `smolagents[telemetry]`, `SmolagentsInstrumentor().instrument()` |
| CrewAI | OpenInference instrumentor over OTLP | OTLP ingest + OpenInference mapper | Package page read **[verified]**: `CrewAIInstrumentor().instrument(tracer_provider=...)`, optional event-listener mode; span list and supported CrewAI versions not stated, check the repository |
| Anything else with OTel | OTLP | OTLP ingest + generic mapper | Standard |

Later candidates (not designed): Google ADK, Pydantic AI, AutoGen, LlamaIndex, Vercel AI SDK, Mastra. The rule for adding one: it ships a mapper table, a recorded fixture trace, and a fidelity badge, nothing else.

---

## 3. Two ways in

### 3.1 OTLP ingest (the main road)

Cloud endpoint, same auth as the rest of the API:

```
POST {base_url}/v1/otlp/v1/traces
Authorization: Bearer <api_key>
Content-Type: application/x-protobuf   (or application/json)
Content-Encoding: gzip                  (optional)
```

Base endpoint for senders: `https://<host>/v1/otlp`. Standard OTLP/HTTP exporters append `/v1/traces` themselves, which is how the LangSmith OTel docs describe it **[verified]**, so users set one base URL and one header. Only HTTP (protobuf and JSON) in v1; gRPC is a later decision (CLOUD_ARCHITECTURE D12).

Responses follow OTLP (`200` with `partial_success` when some spans were rejected, `400`, `401`, `403`, `413`, `429` with `Retry-After`, `5xx`). Limits: the same as `TRACING_REFERENCE.md` section 9 (5 MB batch, 1 MB span).

Project, environment and tenant come from the API key. Optional headers or resource attributes may name a project the key is allowed to write to: `x-orqestra-project`, `orqestra.project`, `deployment.environment`, `service.name` (becomes the agent name when none is given).

Local mode: the SDK can run a tiny local receiver so foreign agents write into the local SQLite store with no account: `orq serve-otlp` (default `http://127.0.0.1:4318`, the standard OTLP port). The same mappers run in both places, so a trace looks identical locally and in the cloud.

### 3.2 Adapters (where OTLP is not enough)

Python helpers in `orqestra.integrations`, each optional (the framework is never a dependency of `orqestra`):

```python
import orqestra as oq
from orqestra.integrations import openai_agents, otel_env

client = oq.Client(api_key="...")          # or local: oq.Client()

# OpenAI Agents SDK: registers a processor; keeps or replaces the default OpenAI exporter
openai_agents.instrument(client, keep_openai_default=True)   # (?) name

# Claude Agent SDK, LangGraph, smolagents, CrewAI: OTLP, so the helper only builds the settings
env = otel_env(client, framework="claude_agent_sdk")   # {"CLAUDE_CODE_ENABLE_TELEMETRY": "1", ...}
```

`otel_env(client, framework=...)` returns a plain dict of environment variables (and, for in-process frameworks, `otel_provider(client)` returns an OpenTelemetry `TracerProvider` already pointed at Orqestra). It never sets global state unless you call `.install()`. For the Claude Agent SDK the dict is passed in `ClaudeAgentOptions(env=...)` or exported in the container **[verified]**; Claude's console exporter must not be used there because stdout is the SDK's message channel **[verified]**.

CLI helper: `orq connect <framework>` prints the exact lines to paste (environment variables or a code snippet) for the current project, and `orq connect --check` sends one test span and shows whether it arrived.

---

## 4. Span schema additions (additive)

New optional fields on `Span` (defaults keep every existing span valid; `schema_version` stays 1 because adding optional fields is compatible, and the field-coverage test is extended):

```python
source: Literal["orqestra", "otlp", "adapter"] = "orqestra"
framework: str | None = None            # "claude_agent_sdk" | "openai_agents" | "langchain" | "langgraph" | "smolagents" | "crewai" | "other"
framework_version: str | None = None    # from telemetry resource attributes when present
fidelity: Literal["full", "standard", "basic"] = "full"
raw_kind: str | None = None             # the sender's own span type or name, kept so nothing is lost
```

Fidelity levels:

| Level | Meaning | Examples |
|---|---|---|
| `full` | produced by the Orqestra SDK | everything: routing, retries, fallbacks, approvals, cost |
| `standard` | a mapper we maintain understood the span kinds, model, tokens, tool calls | OpenAI Agents processor, Claude Agent SDK, OpenInference-instrumented frameworks |
| `basic` | generic OTLP; we show names, timing, status and whatever attributes arrived | unknown or custom instrumentation |

Rules:
1. Unknown attributes are kept under `attributes` with their original names (section 2.2 rule 6 of `TRACING_REFERENCE.md`), plus `orqestra.source_attributes_dropped` if a size cap forced a cut.
2. Orqestra-only fields stay empty for foreign spans and the page shows "not reported by <framework>", never zero.
3. `cost_usd` is computed from reported token counts and our versioned price table when the model name is recognised; `cost_is_estimate=True` and `attributes["cost.source"]="computed"`. If tokens or model are missing, cost stays `None`.
4. The trace page shows a small source badge (framework name, version, fidelity) in the header and span drawer, so nobody mistakes a basic trace for a full one.

---

## 5. Mapping tables (data, one per convention)

Detection order per span (first match wins): `openinference.span.kind` present, then `gen_ai.*` present, then a known name prefix (`claude_code.`), then generic. Mapper tables live in `observe/foreign/<name>.py` as plain dictionaries with `min_version`, `max_version`, and a recorded fixture.

### 5.1 Claude Agent SDK / Claude Code **[verified names; attribute names to read in the Monitoring reference]**

| Incoming span | Orqestra kind | Notes |
|---|---|---|
| `claude_code.interaction` | `agent` | one turn; prompt text only if the user enabled `OTEL_LOG_USER_PROMPTS` |
| `claude_code.llm_request` | `model` | model, latency, token counts as attributes |
| `claude_code.tool` | `tool` | children `claude_code.tool.blocked_on_user` (becomes an `approval` span) and `claude_code.tool.execution` |
| `claude_code.hook` | `custom` (name kept) | needs the detailed beta tracing pair of variables, so often absent |
| subagent spans nested under a parent `claude_code.tool` | `agent` (child) | the delegation chain stays in one trace |

Also: `session.id` becomes `session_id`; `enduser.id` and `tenant.id` resource attributes (the documented way to attribute actions to end users) become `user_id` and a tag; `service.name` becomes the agent name; `TRACEPARENT` propagation means an Orqestra span can be the parent of a Claude run **[verified]**. Log events (`claude_code.tool_result` and others) arrive on the logs signal, not traces; v1 ingests traces only, and logs and metrics are a later endpoint (`/v1/otlp/v1/logs`, `/v1/otlp/v1/metrics`), listed in open questions.

**Second naming seen in practice (from a real trace the owner showed, 2026-10-24, in another tool's viewer).** A Claude Agent SDK app instrumented through a third-party instrumentation (not the CLI's own OTLP export) produced spans named `ClaudeAgentSDK.ClaudeSDKClient.receive_response` (one per assistant turn, with token counts and cost) and `WebSearch` (one per tool call, nested under the turn), under a root named after the user's own function (`financial_report`), with trace status `UNSET`. So a Claude Agent SDK trace may arrive in either shape:

| Incoming span | Orqestra kind | Notes |
|---|---|---|
| `ClaudeAgentSDK.ClaudeSDKClient.receive_response` | `agent` (one per turn) | holds the turn's tokens and cost; input is the user message, output is the assistant text (often markdown) |
| span named after a tool (`WebSearch`, `Read`, `Bash`, ...) under a turn | `tool` | arguments and results as input and output when captured |
| root span named by the user's code | `agent` | status may be `UNSET` |

The mapper selects by span name prefix and attribute presence, so both variants can be ingested; which instrumentation produced the second one, and its exact attribute names, are **not verified** (identify the package from the owner's setup, read its docs, and record a fixture). Status `UNSET` is stored as `status="unset"` and shown as UNSET, never as OK. Model, cost and routing fields that are absent show "not reported by Claude Agent SDK".

### 5.2 OpenAI Agents SDK (adapter) **[verified span helper names; field names to confirm in the Spans reference]**

| Incoming | Orqestra kind |
|---|---|
| trace (workflow name, `trace_id`, `group_id`, metadata) | trace root; `group_id` becomes `session_id` |
| agent span | `agent` |
| generation span | `model` (model, usage, input, output) |
| function span | `tool` |
| guardrail span | `guardrail` |
| handoff span | `handoff` (from-agent, to-agent) |
| transcription, speech, speech group spans | `custom` (names kept) |
| task and turn spans, custom span | `custom` |

IDs: the SDK's trace and span ids are not the W3C hex form; the adapter keeps them in `attributes["openai.trace_id"]` and `attributes["openai.span_id"]` and derives stable Orqestra ids by hashing, so reruns of the same export give the same ids (idempotent).

### 5.3 OpenInference (smolagents, CrewAI, LangChain/LangGraph where used) **[from memory, to check against the spec before building]**

| `openinference.span.kind` | Orqestra kind |
|---|---|
| `LLM` | `model` |
| `TOOL` | `tool` |
| `AGENT` | `agent` |
| `CHAIN` | `custom` (name kept; treated as a step grouping) |
| `RETRIEVER` | `retriever` |
| `EMBEDDING`, `RERANKER` | `custom` (names kept) until we add kinds |
| `GUARDRAIL` | `guardrail` |
| `EVALUATOR` | `evaluator` |

Attribute map (reverse of `TRACING_REFERENCE.md` section 11): `llm.model_name`, `llm.provider`, `llm.token_count.prompt|completion|total`, `input.value`, `output.value`, `llm.input_messages.*`, `llm.output_messages.*`, `tool.name`, `session.id`, `user.id`.

### 5.4 OpenTelemetry GenAI conventions (`gen_ai.*`) **[conventions were still evolving; check the current spec]**

The reverse of section 11 in `TRACING_REFERENCE.md`: `gen_ai.operation.name` (`chat`, `execute_tool`, `invoke_agent`), `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.tool.name`, `gen_ai.agent.name`.

### 5.5 Generic OTLP

Span kind `CLIENT` with any `gen_ai.*` or `llm.*` attribute becomes `model`; otherwise `custom`. Name, timing, status, exception events and all attributes are kept. Fidelity `basic`.

---

## 6. Trace shape rules

1. **Parent links.** Spans are stored by `(trace_id, span_id)`. A span whose parent has not arrived is held for the quiet period (default 60 s); after that it is attached to the trace root with `attributes["orphaned"]=true` and shown with a marker. (LangSmith's OTel endpoint drops spans whose parent never arrives **[verified]**; we keep and flag them instead.)
2. **Mixed traces.** If an Orqestra agent calls a foreign agent (or the reverse) and W3C `traceparent` is passed, both sides share a trace id and the page shows one tree, each span with its own source badge. Orqestra's SDK injects `traceparent` into outgoing HTTP, MCP and subprocess calls only when tracing is on (opt-in per tool).
3. **Idempotency.** Same `(trace_id, span_id)` twice replaces the earlier version (spans are exported when they end, possibly twice).
4. **Late spans** are accepted until the trace is closed by quiet period plus retention rules; after that they are accepted but flagged `late=true`.
5. **Clock skew.** Spans from other processes may have different clocks; durations come from the span's own start and end, and the page never shows a child ending after its parent as an error: it shows a small skew marker.
6. **Size.** Attribute strings above the cap are truncated with `content_state="truncated"`, as for native spans.
7. **Streaming and long runs.** Frameworks that export only on span end are shown as "running" only if they also send a start; otherwise the trace appears when its spans finish.

---

## 7. Privacy and security

- Server-side redaction runs on every foreign span using the project's patterns (the same `oq.Redact` patterns, applied in the ingest worker). Capture mode `metadata` or `none` removes message bodies, tool arguments and tool outputs by attribute family (`input.value`, `output.value`, `llm.*_messages.*`, `gen_ai.*.content`, `claude_code.*` content events) even if the sender included them.
- Defaults match the frameworks' own defaults: the Claude Agent SDK sends no prompt or tool content unless the user opted in **[verified]**; we do not ask them to enable it. The connect helper explains the opt-in switches and what they expose.
- API keys for ingest are separate scopes (`ingest:otlp`), rate limited per project, and revocable. A leaked sender key can write telemetry, nothing else.
- All incoming data is untrusted: strict size and depth limits, attribute count limit, no execution of anything inside a payload, content treated as text everywhere in the UI (escaped).
- Tenant isolation test: a span sent with key A can never appear under key B's project, including via the `x-orqestra-project` header.
- Deletion (user data, retention) works identically for foreign spans because they are ordinary rows.

---

## 8. What works on foreign traces, and what does not

| Feature | Foreign trace | Why |
|---|---|---|
| Trace list, filters, search, span tree, timeline, input/output | yes | spans |
| Tokens and latency | yes if reported | attributes |
| Cost | computed when model and tokens known | price table |
| Graph view of agents and handoffs | yes for OpenAI handoffs and framework agent spans; partial otherwise | needs kind and parent |
| Scores, annotations, datasets from traces | yes | span ids |
| Online evals and LLM judges | yes (judges run in our workers over stored spans) | spans |
| Alerts (error rate, latency, cost) | yes | derived from spans |
| Routing, fallback, retry detail, approval waits | not unless the framework reports it | Orqestra-only fields |
| Replay a run from a trace | no | we do not own the foreign runtime |
| Fine-tuning datasets from traces | yes for model spans with full capture | spans |

---

## 9. Deploying foreign agents (a separate, later feature)

Monitoring only needs telemetry. Deploying needs us to run someone else's code. That is a different level of work and risk, so it is a separate phase with honest limits.

**Phase D1, "bring your container".** `orq deploy --image` or `orq deploy ./project --framework langgraph` builds from a project with a small manifest (`orqestra.yaml`: entrypoint, port, health path, env names, resources). The platform runs it on the runtime plane (`CLOUD_ARCHITECTURE.md` section 7): environments, secrets, versions, canary, rollback, autoscale, logs, per-deployment keys and budgets, the OpenAI-compatible or HTTP endpoint in front, and traces through OTLP. **Not provided in D1:** durable resume after a crash, platform approvals, exactly-once tool effects. These need the agent to run on Orqestra's runtime, and we say so in the console.

**Phase D2, "thin entrypoint contract".** A documented small interface (`invoke`, `stream`, `health`) that a framework wrapper implements, so the platform can start runs with a run id, cancel them, pass user and session ids, enforce timeouts and collect usage. Wrappers for the five frameworks live in `orqestra.integrations.*` and are optional.

**Phase D3, "durable where possible".** Frameworks with their own checkpointers (LangGraph) can be pointed at an Orqestra-hosted store so a restarted pod resumes. Everything is optional and per framework; we promise only what a test proves.

Isolation is the same as for any customer code: own pods, no platform secrets, egress allow-list, workload identity, resource limits (`CLOUD_ARCHITECTURE.md` section 7; sandbox technology decision D6 applies). Running unreviewed third-party agent code is the highest-risk part of the cloud, which is why it comes after monitoring and after the sandbox work.

---

## 10. Testing

Each framework gets a **recorded fixture**: a trace captured from a small real agent, stored in the repo (no secrets), plus the expected Orqestra spans. CI replays the fixture through the mapper and compares. Separate, optional, owner-run live scripts run the real framework with real keys.

1. Fixture replay per mapper: kinds, parent links, model, tokens, tool names, status, error info.
2. Mapper version drift: a fixture from an older and a newer framework version both pass; an unknown span name falls back to `basic` and never raises.
3. OTLP protocol tests: protobuf and JSON, gzip, partial success, `429` with `Retry-After`, oversize batch, invalid protobuf, empty batch.
4. Idempotency: the same batch twice gives the same stored spans.
5. Orphan handling: child arrives before parent; parent never arrives (flagged and attached after quiet period).
6. Privacy: capture `metadata` strips bodies from every convention; redaction patterns apply; a secret-looking attribute never appears in storage or the UI.
7. Tenant isolation with the project header trick.
8. Field coverage: every field the trace page shows is either populated by the mapper or shown as "not reported".
9. Cost: computed cost matches the price table; unknown model gives `None`, never `0`.
10. Mixed trace: an Orqestra span and a foreign span share one trace through `traceparent`.
11. Never-break test: an adapter whose exporter raises or hangs does not slow or fail the host agent (fake clock, bounded queue).
12. Local receiver: `orq serve-otlp` and the cloud endpoint produce identical stored spans for the same fixture.

---

## 11. Build order and where it fits

| Step | Deliverable | Needs | Done when |
|---|---|---|---|
| F1 | Foreign `Span` fields (section 4) and the mapper interface; generic OTLP mapper | tracing steps 1 to 5 | tests 2, 8 on a fixture |
| F2 | Local OTLP receiver `orq serve-otlp` + `otel_env` / `otel_provider` helpers | F1, local store | an OpenInference-instrumented smolagents or CrewAI run shows in the local trace page |
| F3 | OpenInference and `gen_ai` mappers | F1 | tests 1, 2, 9 for smolagents, CrewAI, LangGraph fixtures |
| F4 | Claude Agent SDK mapper | F1 | fixture test; live script with a real run |
| F5 | OpenAI Agents SDK adapter | F1 | tests 1, 4, 11; confirm field names from the Spans reference first |
| F6 | Cloud OTLP ingest endpoint | cloud phase 1 | tests 3, 5, 6, 7, 12 |
| F7 | Source badges and fidelity in the trace page; connect guide pages per framework | Stage 9 | page shows a foreign trace with its badge |
| F8 | Logs and metrics endpoints (optional) | F6 | decision in open questions |
| D1 to D3 | Deploy foreign agents (section 9) | cloud phase 3 runtime and sandbox | each phase has its own exit gate |

F1 to F5 work locally with no cloud, so the Orqestra SDK can already be a useful local trace viewer for other frameworks.

---

## 12. Sources and open questions

Opened on 2026-10-24:
- Claude Agent SDK, [Observability with OpenTelemetry](https://code.claude.com/docs/en/agent-sdk/observability)
- OpenAI Agents SDK, [Tracing](https://openai.github.io/openai-agents-python/tracing/) and [Processor interface reference](https://openai.github.io/openai-agents-python/ref/tracing/processor_interface/)
- LangSmith, [Trace with OpenTelemetry](https://docs.langchain.com/langsmith/trace-with-opentelemetry)
- Hugging Face, [smolagents: inspect runs](https://huggingface.co/docs/smolagents/tutorials/inspect_runs)
- PyPI, [openinference-instrumentation-crewai](https://pypi.org/project/openinference-instrumentation-crewai/)

Not yet read, needed before building: OpenInference semantic conventions; OpenTelemetry GenAI semantic conventions (current version); the Claude Code Monitoring reference (attribute names); the OpenAI Agents SDK Spans reference; the CrewAI repository (supported versions and span list).

Open questions:
1. Accept logs and metrics (Claude Agent SDK sends them as separate signals) in v1, or traces only?
2. gRPC OTLP in addition to HTTP, and when (CLOUD_ARCHITECTURE D12).
3. Quiet period for orphaned spans (60 s default) and whether it is per project.
4. Should `oq.Client` offer `client.instrument("langgraph")` as one call, or keep helpers under `orqestra.integrations` only?
5. Which frameworks go in the first public release (suggest: OpenAI Agents SDK, LangGraph, Claude Agent SDK; the rest follow).
6. Deploy D1: container only, or also a build service that detects the framework?
7. Pricing and quotas for foreign-trace ingest (same as native, or separate).
8. Whether to open-source the mappers as a standalone package so other platforms can use them (affects license decision D3).
