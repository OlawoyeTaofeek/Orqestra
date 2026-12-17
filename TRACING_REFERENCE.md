# Orqestra tracing: full reference

**Status: design target, written 2026-10-23. Not built.** `TRACING_USAGE.md` shows how tracing is *used*. This file defines the structures behind it: every type, every argument, what each call returns, what can go wrong, how the local store and the cloud wire format look. Build Stage 5.1 from this file; the trace page (Stage 9) reads only what is defined here.

**Other frameworks:** how traces from the Claude Agent SDK, OpenAI Agents SDK, LangChain/LangGraph, smolagents and CrewAI are converted into this `Span` is in `FRAMEWORK_INTEGRATIONS.md` (a later layer; adds optional fields `source`, `framework`, `framework_version`, `fidelity`, `raw_kind`, see section 2.2b below).

**What already exists in the code (checked 2026-10-23, read-only):**

| Existing | Where | How tracing uses it |
|---|---|---|
| `Event` base class with `trace_id`, `span_id`, `parent_span_id`, `run_id`, `step_id`, `session_id`, `agent`, `attributes`, `timestamp`, `sequence` | `core/events.py` | the raw material; spans are built from events |
| Events `RunStarted/Completed/Failed/Cancelled/Paused/Resumed`, `StepStarted/Completed/Failed`, `LLMRequestStarted/Completed/Failed`, `LLMRouted`, `LLMRetryScheduled`, `LLMFallbackTriggered`, `ToolRequested/Started/Completed/Failed`, `ApprovalRequested/Resolved`, `GuardrailTriggered`, `HookExecuted`, `BudgetWarning/Exceeded`, `MessageAdded`, `CustomEvent` | `core/events.py` | each maps to a span or a span event (section 3) |
| `EventBus`, `EventLog`, `Subscription` | `core/events.py` | exporters are subscribers |
| `new_trace_id()` (32 hex), `new_span_id()` (16 hex), prefixed time-sortable ids, `idempotency_key(...)` | `core/ids.py` | W3C-compatible ids, so OTLP export needs no conversion |
| `Usage` (`input_tokens`, `output_tokens`, `total_tokens`, `cached_input_tokens`, `cache_write_tokens`, `reasoning_tokens`, `input_audio_tokens`, `output_audio_tokens`, `cost_usd`, `provider_data`) | `core/usage.py` | token and cost fields of a span |
| `OrqestraModel` (immutable, unknown fields rejected) | `core/models.py` | base of every type below |
| `ChatResponse` (`request_id`, `provider`, `model`, `finish_reason`, `usage`, `latency_ms`, `attempts`, `fallback_used`, `routing`) | `llm/` | filled into model-call spans |

**What is new (everything else in this file):** the `Span` and `Trace` records, the event-to-span builder, the context API, `oq.Tracing`, `oq.Redact`, `oq.RunConfig`, `oq.Client`, exporters, the SQLite store, the cloud wire format, scores, the query API.

Model strings are `"provider:model"`. All new code adds files and fields with defaults; nothing existing is renamed.

---

## 1. Concepts in one page

- A **trace** is one top-level operation: one `llm.chat(...)`, one `agent.invoke(...)`, one flow run. It has a `trace_id` (32 hex characters).
- A **span** is one step inside it: an agent run, a model call, a tool call, a guardrail check, an approval wait. It has a `span_id` (16 hex) and a `parent_span_id` (empty for the root). Spans form a tree.
- A **span event** is a small timestamped note on a span (a retry was scheduled, a chunk of text arrived, a budget warning).
- A **score** is a number, label or boolean attached to a trace or a span (human feedback, judge result, rule check).
- A **session** groups traces that belong to one conversation or one user visit (`session_id`).
- A **run** (`run_id`) is the durable execution record of an agent or flow; a trace is how you look at it. One run has one trace, a resumed run continues the same trace.
- **Capture mode** decides whether message text and tool payloads are stored.
- An **exporter** receives finished spans and sends them somewhere (local store, cloud, OTLP, Langfuse, LangSmith, console).

Flow of data, one direction only:

```
your code -> LLM / Agent / ToolExecutor -> EventBus -> SpanBuilder -> Redactor -> Sampler -> exporters
                                                                              |-> local store (always first)
```

The model layer never knows exporters exist. Exporters never change what a run returns.

---

## 2. Data model

All types are pydantic models derived from `OrqestraModel` (immutable, unknown fields rejected), in a new module `orqestra/observe/types.py`. Datetimes are timezone-aware UTC. Durations are integers in milliseconds (`duration_ms`), except `latency_s` on summaries.

### 2.1 Enumerations

```python
SpanKind = Literal[
    "agent",        # an agent, flow or subagent run (root or nested)
    "model",        # one LLM call (all attempts inside it)
    "tool",         # a tool call
    "retriever",    # RAG / search / memory lookup
    "guardrail",    # an input, output or tool guard check
    "handoff",      # control passed to another agent
    "approval",     # waiting for a human decision
    "context",      # offload, clear, compaction, cache-layout events
    "checkpoint",   # a durability checkpoint write
    "evaluator",    # a judge or rule evaluator running inside a trace
    "custom",       # your own span (client.span / client.trace)
]

SpanStatus = Literal["ok", "error", "cancelled", "paused", "running"]
# "running": started, no end seen yet (live view). "paused": waiting on approval or a human.

CaptureMode = Literal["full", "metadata", "none"]
```

### 2.2 `Span`

```python
class Span(OrqestraModel):
    # identity
    trace_id: str                      # 32 hex
    span_id: str                       # 16 hex
    parent_span_id: str | None = None  # None for the root span
    kind: SpanKind
    name: str                          # "support-agent", "openai:gpt-4o-mini", "lookup_order", "pii_guard"

    # time
    start_time: datetime
    end_time: datetime | None = None   # None while running
    duration_ms: int | None = None     # end - start; None while running

    # outcome
    status: SpanStatus = "running"
    error: ErrorInfo | None = None     # the existing ErrorInfo (type, code, message, retryable, ...)

    # grouping (copied down from the client/RunConfig so any span can be filtered)
    project: str | None = None
    environment: str | None = None
    run_id: str | None = None
    step_id: str | None = None
    session_id: str | None = None
    user_id: str | None = None         # from your application, never from the model
    agent: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = {}      # free-form, redacted, size-limited

    # content (subject to capture mode; None means "not stored", see content_state)
    input: Any | None = None
    output: Any | None = None
    content_state: Literal["stored", "not_stored", "redacted", "truncated"] = "stored"
    content_size_chars: int | None = None   # original size, recorded even when truncated or not stored

    # numbers (model spans fill these; other spans may roll up children)
    usage: Usage | None = None
    cost_usd: float | None = None      # None = unknown (price missing), never 0 as a guess
    cost_is_estimate: bool = False

    # kind-specific attributes, see 2.4
    attributes: dict[str, Any] = {}

    # events that happened inside this span
    events: tuple[SpanEvent, ...] = ()

    schema_version: int = 1
```

Rules:
1. `span_id` is unique within a trace. `(trace_id, span_id)` is the primary key everywhere.
2. `end_time >= start_time`; `duration_ms` is derived and stored.
3. `cost_usd is None` means unknown; the page shows "n/a", the totals show "partial" (section 2.5).
4. A span with `content_state="not_stored"` has `input=None` and `output=None`; the page says "Content not stored (capture mode: metadata)".
5. `metadata` keys are strings; values are JSON types; the whole dict is capped (default 8 KiB) with the overflow dropped and counted in `attributes["metadata_dropped"]`.
6. Attributes use dotted names per kind (2.4). Unknown attributes are allowed and shown in the Attributes tab, never dropped.

### 2.2b Optional fields for spans that come from other frameworks (later layer)

Added after `schema_version`'s neighbours with defaults, so every span above stays valid and `schema_version` stays 1. Details and mapping tables: `FRAMEWORK_INTEGRATIONS.md` sections 4 and 5.

```python
source: Literal["orqestra", "otlp", "adapter"] = "orqestra"
framework: str | None = None            # "claude_agent_sdk", "openai_agents", "langchain", "langgraph", "smolagents", "crewai", "other"
framework_version: str | None = None
fidelity: Literal["full", "standard", "basic"] = "full"
raw_kind: str | None = None             # the sender's own span type or name, kept so nothing is lost
```

Rule: fields Orqestra does not receive from a foreign span stay `None` and the page says "not reported by <framework>"; they are never filled with zeros or guesses.

### 2.3 `SpanEvent`

```python
class SpanEvent(OrqestraModel):
    name: str                          # "retry.scheduled", "fallback.triggered", "budget.warning", "stream.first_token", "guardrail.triggered", "exception"
    timestamp: datetime
    attributes: dict[str, Any] = {}
```

### 2.4 Attributes per span kind

Fields marked R are required for that kind (the field-coverage test checks them); the rest appear when known. `*` marks fields subject to capture mode.

**`model`**

| Attribute | Type | Meaning |
|---|---|---|
| `llm.provider` R | str | `openai`, `anthropic`, `google`, ... |
| `llm.model` R | str | model actually used, e.g. `gpt-4o-mini` |
| `llm.model_requested` | str | what the caller asked for (differs when routing or fallback changed it) |
| `llm.request_id` | str | provider request id for support tickets |
| `llm.finish_reason` R | str | `stop`, `length`, `tool_calls`, `content_filter`, `error` |
| `llm.temperature`, `llm.top_p`, `llm.max_tokens`, `llm.seed` | number | request settings |
| `llm.stream` | bool | streamed or not |
| `llm.ttft_ms` | int | time to first token, streams only |
| `llm.attempts` R | int | number of attempts made |
| `llm.attempt_log` | list | one entry per attempt: `{n, provider, model, status, error_code, latency_ms, retry_after_ms}` |
| `llm.fallback_used` | bool | |
| `routing.strategy` | str | `cost`, `latency`, `quality`, `ordered`, ... |
| `routing.reason` | str | one sentence, "why this model" |
| `routing.candidates` | list | `{model, score, healthy, excluded_reason}` |
| `llm.messages` `*` | list | input messages (also in `input`) |
| `llm.tools_offered` | list[str] | tool names offered to the model |
| `llm.tool_calls` `*` | list | tool calls the model asked for |
| `llm.response_format` | str | `text`, `json_schema:<name>` |
| `llm.parse_ok` | bool | structured-output parse result |
| `cache.read_tokens`, `cache.write_tokens` | int | prompt cache usage (also in `usage`) |

**`tool`**

| Attribute | Type | Meaning |
|---|---|---|
| `tool.name` R | str | |
| `tool.call_id` R | str | the model's tool call id |
| `tool.arguments` `*` R | dict | validated arguments |
| `tool.result` `*` | any | return value (also in `output`) |
| `tool.idempotency_key` | str | from `idempotency_key(...)`; same key on resume |
| `tool.requires_approval` | bool | |
| `tool.approval_id` | str | links to the `approval` span |
| `tool.retries` | int | |
| `tool.side_effect` | `none`/`read`/`write`/`money` | declared on the tool |
| `tool.sandbox` | str | sandbox name when executed in one |

**`agent`**

| Attribute | Type | Meaning |
|---|---|---|
| `agent.name` R | str | |
| `agent.kind` | `agent`/`flow`/`subagent`/`deep` | |
| `agent.instructions_hash` | str | hash of the system prompt, so prompt changes are visible without storing text |
| `agent.prompt_version` | str | when a prompt registry is used |
| `agent.rounds` | int | model rounds used |
| `agent.max_rounds` | int | limit |
| `agent.budget_usd`, `agent.budget_spent_usd` | float | |
| `agent.resumed_from_checkpoint` | str | checkpoint id when a run was resumed |
| `agent.parent_agent` | str | for subagents |

**`guardrail`**: `guard.name` R, `guard.stage` R (`input`/`output`/`tool`), `guard.result` R (`pass`/`block`/`modify`/`warn`), `guard.reason`, `guard.matched` (counts only, never the matched text in `metadata` capture mode).

**`approval`**: `approval.id` R, `approval.requested_by` (agent), `approval.assigned_to`, `approval.decision` (`approved`/`rejected`/`edited`/`expired`), `approval.decided_by`, `approval.wait_ms` R, `approval.reason`, `approval.edited_arguments` `*`.

**`handoff`**: `handoff.from` R, `handoff.to` R, `handoff.payload_type`, `handoff.payload` `*`.

**`retriever`**: `retriever.source` R, `retriever.query` `*`, `retriever.top_k`, `retriever.hits` (list of `{id, score, source, text*}`), `retriever.latency_ms`.

**`context`**: `context.action` R (`offload`/`clear`/`compact`/`cache_layout`), `context.tokens_before`, `context.tokens_after`, `context.file_ref` (where an offloaded body went), `context.summary` `*`.

**`checkpoint`**: `checkpoint.id` R, `checkpoint.step` R, `checkpoint.size_bytes`, `checkpoint.backend`.

**`evaluator`**: `eval.name` R, `eval.kind` (`judge`/`rule`/`human`), `eval.score`, `eval.label`, `eval.reasoning` `*`.

**`custom`**: whatever you set.

### 2.5 `Trace` and `TraceSummary`

```python
class TraceSummary(OrqestraModel):          # what lists show; cheap to compute and store
    trace_id: str
    name: str                               # RunConfig.name or root span name
    project: str | None
    environment: str | None
    start_time: datetime
    end_time: datetime | None
    latency_s: float | None
    status: SpanStatus
    root_kind: SpanKind
    session_id: str | None
    user_id: str | None
    tags: tuple[str, ...]
    span_count: int
    error_count: int
    model_calls: int
    tool_calls: int
    usage: Usage                            # summed over model spans
    cost_usd: float | None                  # sum of known costs
    cost_complete: bool                     # False if any model span had unknown cost
    models: tuple[str, ...]                 # distinct "provider:model" used
    input_preview: str | None               # first 200 chars, subject to capture mode
    output_preview: str | None
    scores: dict[str, float | str | bool]   # latest score per name

class Trace(OrqestraModel):
    summary: TraceSummary
    spans: tuple[Span, ...]                 # ordered by start_time, then sequence
    scores: tuple[Score, ...]
    def root(self) -> Span: ...
    def children(self, span_id: str) -> tuple[Span, ...]: ...
    def find(self, *, kind: SpanKind | None = None, name: str | None = None) -> tuple[Span, ...]: ...
    def to_json(self, *, indent: int | None = 2) -> str: ...      # same JSON as the page's "Copy as JSON"
    @classmethod
    def from_json(cls, text: str) -> "Trace": ...                 # open a shared trace file
```

Totals rule: `TraceSummary.usage` and `cost_usd` count **model spans only** (parents never re-add their children's numbers), so nothing is double-counted. Span-level `cost_usd` on a non-model span is the roll-up of its descendants and is labelled "rolled up" in the page.

### 2.6 `Score`

```python
class Score(OrqestraModel):
    score_id: str                           # "scr_..." time-sortable
    trace_id: str
    span_id: str | None = None              # None = whole trace
    name: str                               # "helpful", "grounded", "thumbs"
    value: float | bool | str               # number, boolean or label
    data_type: Literal["numeric", "boolean", "categorical"]
    source: Literal["user", "judge", "rule", "api", "reviewer"] = "api"
    comment: str | None = None
    created_by: str | None = None           # user or evaluator name
    created_at: datetime
    metadata: dict[str, Any] = {}
```

A score is append-only. "Latest per name" is what summaries show; the full history stays.

---

### 2.7 Showing content properly in the trace page

Models and tools return formatted text (headings, tables, lists, code), JSON and, later, images. The page must show them as readable as the tool that produced them, without ever trusting them. Prototype: published trace page, version 4 (a Claude Agent SDK sample trace with a markdown report).

**Content types and how each is shown**

| Content | Detection | Display |
|---|---|---|
| Plain text | default | wrapped text, "Show more" when long |
| Markdown | message role `assistant` or `user` text that contains headings, tables, lists, bold, quotes or fenced code | rendered by default, with a **Raw / Rendered** toggle per message |
| JSON (tool arguments and results, structured output) | value is an object or array | pretty-printed, monospace; collapsible nodes and a "Copy" button are a later addition |
| Code block | fenced code in markdown, or content type `code` | monospace block, horizontal scroll, language label when given |
| Table | markdown pipe table | real table with header row, right-aligned numeric columns when the separator row says so, horizontal scroll inside its own box |
| Image, audio, file | `content_type` starts with `image/`, `audio/` or a stored file reference | thumbnail or player or file card; shown only when capture mode stored it |
| Unknown or binary | anything else | type, size and "not displayed" |

**Markdown subset supported (own renderer, no third-party code in the page):** headings 1 to 6, paragraphs, bold, italic, inline code, fenced code, ordered and unordered lists, blockquotes, horizontal rules, pipe tables with alignment, links with `http` or `https` only. Not supported on purpose: raw HTML, images from remote URLs, scripts, `javascript:` or `data:` links, footnotes. Nested lists, task lists and syntax highlighting are later.

**Safety rules (all must hold; tests in `HARDENING.md`)**
1. Every character is HTML-escaped first; markup is produced only from the supported syntax, never passed through.
2. Links open in a new tab with `rel="noopener noreferrer"`; only `http` and `https` are linked.
3. Remote images are never loaded automatically (they can leak that someone opened the trace); they show as a link or a "load image" button.
4. Rendering never executes content, never fetches anything, and has a size cap (very long content is clamped with "Show more").
5. What is displayed is what is stored: when capture mode is `metadata` or content was redacted, the page shows "Content not stored" or the redaction marks, never a blank.
6. The **raw** view is always available, so a rendering bug can never hide what the model actually wrote.

**Layout rules:** Input and Output are collapsible sections (state remembered while the drawer is open); long tables scroll inside their own box instead of widening the page; the text and tables use the same width as the rest of the drawer on a phone.

**Fields shown as "not reported"**, not as zero: `status` (shown `UNSET` when a framework sent none), `cost`, `model`, token counts (`FRAMEWORK_INTEGRATIONS.md` section 4).

---

### 2.8 Evaluation results shown with a span, and Signal issues

**Evaluation results** are `Score` rows (section 2.6) attached to a span or trace. The page shows them in four places (prototype version 5): a row of chips under the span header (`name: result`), an "N evals" pill on the span in the tree, an **Evaluations** tab with a table (evaluator, type, result, score, explanation, judge model), and a "Trace evals" row in the trace header for the root span's results. Rules:
1. Chip colour: red when the result failed, green with a person icon when it came from a human, neutral when the evaluator has no pass or fail meaning (for example a label such as "not actionable"). A neutral result is never drawn as a pass.
2. Type is `llm` (judge model named, its cost recorded), `code` or `human`. Human results come from Feedback and labeling queues.
3. Every result has an explanation string when the evaluator produced one; the table never invents one.
4. Results from evaluators the user added in the page are stored as scores like any other.

**Signal issues** are findings derived from stored spans and scores, shown in the project's Signal tab. Locally they are found by **deterministic rules** (no model call, nothing leaves the machine); in the cloud the same issue records can also carry model-written analysis. An issue record:

```python
class Issue(OrqestraModel):
    id: str                       # stable: "<project>:<rule key>"
    project: str
    rule: str                     # "no_evaluators" | "slow_traces" | "budget_stops" | "routes_failed" | "fallback_rate" | "inconsistent_answers" | ...
    severity: Literal["High", "Medium", "Low"]
    title: str
    entity: str                   # usually the agent or trace name; groups the "Issues found" chart
    trace_ids: tuple[str, ...]    # matching traces, newest first
    first_seen: datetime
    last_seen: datetime
    overview: str                 # markdown
    why_it_matters: str           # markdown
    evidence: str                 # markdown, always built from stored spans (counts, durations, ids)
    proposed_fix: tuple[str, ...] # ordered steps, markdown
    quotes: tuple[tuple[str, str], ...] = ()   # (trace_id, short quote) pairs, for contradictions
    state: Literal["open", "muted", "fixed"] = "open"
    source: Literal["rules", "model"] = "rules"
```

First rules (all computed from spans, thresholds are settings): no evaluator attached; trace slower than 30 s (High at 60 s), with a check for repeated tool calls that ran one after another and could run in parallel; runs stopped by a budget; calls where every route failed; fallback model used on a share of calls; the same input producing different outputs within 8 hours. A fixed issue reopens when a new matching trace arrives. A muted issue stays listed, greyed. The Signal page shows: issues found (donut by entity), issues over time (per day), the detected-issues list (sort by severity or recency) and the detail (overview, why it matters, evidence, proposed fix, example traces) with actions Create evaluator, Add to dataset, Copy link, Copy issue details, Mute, Mark as fixed. Evidence is always checkable: every number links back to traces.

---

### 2.9 The assistant panel (Orqy) and provider keys

A collapsible panel on the right of the app, open from the top bar (Ctrl or Cmd + J), from the trace drawer, and from Home. It stays open while you move between pages and traces.

- **Context it sees, shown as chips:** the page (for example `lagos-shop-support / Traces`), the open trace id, and the selected span. Nothing else. Everything it reads goes through the same privacy mode and redaction as the page, so redacted fields stay redacted and a `metadata` or `none` trace gives it no bodies.
- **Two kinds of answer, always labelled.** (1) *Skills computed from stored data, no model:* explain this trace, where the time went, what failed or retried, find critical issues (from Signal), summarize evaluations (pass rates), open the evaluator screen. These work with no provider and say "Computed from your stored traces. No model was used." (2) *Free questions:* need a connected provider; without one the panel says so and offers "Add a provider key". It never invents an answer.
- **Provider keys.** One AI providers dialog (panel gear, Settings, and the judge step open the same one). Ready now: OpenAI, Anthropic; Ollama needs an address, not a key; Gemini, DeepSeek and OpenRouter show as planned until their provider stage ships. Locally the key stays with the user (environment variable or OS keychain via `orq keys add <provider>`) and nothing goes to Orqestra. In Cloud the key is a workspace secret: encrypted at rest, shown only as its last four characters, every use in the audit log, removable at any time. Keys are never written to traces, logs, exports or the assistant's own context.
- **Same connection everywhere.** The model list in Orqy and in the judge step is built from the connected providers only. A judge evaluator with no connected provider shows "Needs provider key" in the Evaluators list instead of failing silently.
- **Cost and traceability.** Orqy's own model calls are traced as `assistant` spans in a separate internal project and their cost is shown to the user; they never appear mixed into the user's agent traces.
- **Tools it may call (Cloud, later):** read-only by default (list traces, read a span, list issues, list evaluators). Creating an evaluator or labelling traces needs a click from the user on a preview of the change.

## 3. From events to spans

`SpanBuilder` is an `EventBus` subscriber. It keeps an open-span table per `trace_id` and writes a span when it closes (and a `running` snapshot when live view is on).

| Event(s) | Span or span event | Notes |
|---|---|---|
| `RunStarted` ... `RunCompleted/Failed/Cancelled` | `agent` span (root if no parent) | `RunPaused` sets `status="paused"` and adds a span event; `RunResumed` adds a span event and reopens the same span |
| `StepStarted` ... `StepCompleted/Failed` | `agent` child or span event | one step per round; kept as span event unless it holds children |
| `LLMRequestStarted` ... `LLMRequestCompleted/Failed` | `model` span | `LLMRouted` fills `routing.*`; `LLMRetryScheduled` and `LLMFallbackTriggered` become span events and entries of `llm.attempt_log` |
| `ToolRequested` | records intent on the model span (`llm.tool_calls`) | |
| `ToolStarted` ... `ToolCompleted/Failed` | `tool` span | |
| `ApprovalRequested` ... `ApprovalResolved` | `approval` span, child of the tool span | duration is the human wait |
| `GuardrailTriggered` | `guardrail` span | one per check, including passes if guard tracing is on |
| `HookExecuted` | span event on the active span | |
| `BudgetWarning`, `BudgetExceeded` | span event on the active span; exceed also sets `status="error"` with code `budget_exceeded` | |
| `MessageAdded` | span event `message.added` (metadata only unless `capture="full"`) | |
| `CustomEvent` | span event, or a `custom` span if it carries `span_name` | |
| `UnknownEvent` | span event `unknown`, attributes kept | forward compatibility |

Builder rules (each has a test):
1. **Parenting** comes from `parent_span_id` on the event; when absent, from the active span in the context (section 4); when neither exists, the span is a root.
2. **Out-of-order or missing events**: an `end` with no `start` creates the span with `start_time=end.timestamp - duration` if known, flagged `attributes["incomplete"]=true`. A `start` with no `end` stays `running` and is closed as `status="error"`, code `abandoned`, after `abandon_after_s` (default 3600) by the sweeper.
3. **Idempotent**: replaying the same event (same `event_id`) changes nothing.
4. **Concurrency**: tool calls run in parallel get sibling spans with overlapping times; ordering is by `start_time` then `sequence`.
5. **Resume**: a resumed run keeps its `trace_id`; spans already written are not rewritten; new spans link to the same root.
6. **Size**: payloads over `max_payload_chars` are truncated with `content_state="truncated"` and the original length in `content_size_chars`.

---

## 4. Context propagation

```python
# orqestra/observe/context.py
def current_trace_id() -> str | None: ...
def current_span() -> ActiveSpan | None: ...
def copy_context() -> ContextSnapshot: ...         # use with threads / executors
def run_in_context(snapshot, fn, *args, **kw): ...
```

Built on `contextvars`, so it follows `await`, tasks created with `asyncio.create_task` (context copied automatically) and `asyncio.to_thread`. Plain `threading.Thread` and `ThreadPoolExecutor` do **not** inherit it automatically: wrap with `oq.copy_context()` (documented, tested). Two concurrent runs never share a context.

`ActiveSpan` (what `client.span(...)` yields):

```python
class ActiveSpan:
    trace_id: str
    span_id: str
    def set_input(self, value: Any) -> None: ...
    def set_output(self, value: Any) -> None: ...
    def set_attribute(self, key: str, value: Any) -> None: ...
    def set_attributes(self, values: Mapping[str, Any]) -> None: ...
    def set_metadata(self, key: str, value: Any) -> None: ...
    def add_event(self, name: str, **attributes: Any) -> None: ...
    def set_usage(self, usage: Usage, *, cost_usd: float | None = None) -> None: ...
    def set_status(self, status: SpanStatus, *, error: ErrorInfo | None = None) -> None: ...
    def score(self, name: str, value: float | bool | str, *, comment: str | None = None) -> Score: ...
```

If the body raises, the span ends `status="error"` with an `ErrorInfo` built from the exception, and the exception is re-raised unchanged.

---

## 5. Configuration objects

### 5.1 `oq.Tracing`

```python
class Tracing(OrqestraModel):
    exporters: tuple[Exporter | ExporterSpec, ...] = (local(),)
    capture: CaptureMode = "full"
    sample_rate: float = 1.0                       # 0.0 to 1.0
    always_keep: tuple[Literal["errors", "slow", "approvals", "paused", "scored_low"], ...] = ("errors", "approvals")
    slow_threshold_s: float = 30.0                 # what "slow" means
    redact: Redact = Redact()
    max_payload_chars: int = 20_000
    max_metadata_bytes: int = 8_192
    max_spans_per_trace: int = 5_000               # beyond this, extra spans are counted, not stored
    guard_pass_spans: bool = False                 # create spans for guardrail checks that passed
    live: bool = True                              # write `running` snapshots so the page can show a run in progress
    abandon_after_s: int = 3600
    flush_on_exit: bool = True
```

| Argument | Allowed | Default | Validation error if wrong |
|---|---|---|---|
| `exporters` | exporter objects or `"local"`, `"cloud"`, `"console"` | local only | `ConfigError("unknown exporter 'x'")` |
| `capture` | `full`, `metadata`, `none` | `full` | `ConfigError` |
| `sample_rate` | 0.0 to 1.0 | 1.0 | `ConfigError("sample_rate must be between 0 and 1")` |
| `always_keep` | listed values | errors, approvals | `ConfigError` |
| `max_payload_chars` | 256 to 10,000,000 | 20,000 | `ConfigError` |
| `max_spans_per_trace` | 10 to 100,000 | 5,000 | `ConfigError` |

Shorthand accepted by `oq.Client(tracing=...)`: `"local"`, `"cloud"`, `"both"`, `"off"`, a `Tracing` object, or a plain dict with the same keys (what the `observe:` block becomes).

### 5.2 `oq.Redact`

```python
class Redact(OrqestraModel):
    keys: tuple[str, ...] = ("authorization", "api_key", "apikey", "password", "secret", "token", "cookie", "set-cookie")
    patterns: tuple[str, ...] = (r"sk-[A-Za-z0-9_\-]{20,}", r"Bearer\s+[A-Za-z0-9._\-]+")
    guards: tuple[str, ...] = ()                   # names from oq.guards.register(...), e.g. "redact_ng_ids"
    replacement: str = "[redacted]"
    case_sensitive_keys: bool = False
    apply_to: tuple[Literal["input", "output", "metadata", "attributes", "errors"], ...] = ("input", "output", "metadata", "attributes", "errors")
```

Behaviour: key matches replace the value at any depth in dicts; patterns run over every string; named guards run over strings and may mask partially (last four digits kept, etc., per guard). Exceptions' messages and tracebacks are redacted too (`errors`). Redaction happens once, before any exporter sees the span, and before the local store writes it. A redaction that changes a field sets `content_state="redacted"` and adds `attributes["redaction.fields"]=<count>` (counts only).

If a pattern is an invalid regex the client fails at construction (`ConfigError`), not at the first span.

### 5.3 `oq.RunConfig`

```python
class RunConfig(OrqestraModel):
    name: str | None = None                        # trace name
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = {}
    session: str | None = None                     # becomes session_id
    user: str | None = None                        # becomes user_id
    capture: CaptureMode | None = None             # per-call override; can only be stricter than the client/project minimum
    sample: bool | None = None                     # force keep (True) or drop (False) this trace
    trace_id: str | None = None                    # continue an existing trace (e.g. from an incoming `traceparent`)
    parent_span_id: str | None = None
    run_id: str | None = None                      # resume or name a durable run
    max_rounds: int | None = None                  # agent runs (documented in TOOLKIT_USAGE 24.2)
    max_cost_usd: float | None = None
    timeout_s: float | None = None
    callbacks: tuple[Callable[..., Any], ...] = () # extra subscribers for this call only
```

Passed as `config=` to `llm.chat/achat/stream`, `agent.invoke/ainvoke/stream/astream/batch/abatch`. Unused fields for a given call are ignored, not errors. Where a field exists both on the client and in `RunConfig`, the per-call value wins, except `capture`, which can only tighten.

---

## 6. `oq.Client`

### 6.1 Constructor

```python
class Client:
    def __init__(
        self,
        *,
        api_key: str | None = None,               # cloud key; env ORQESTRA_API_KEY
        base_url: str | None = None,              # env ORQESTRA_BASE_URL; default https://api.orqestra.example (placeholder)
        mode: Literal["auto", "local", "cloud"] = "auto",
        project: str | None = None,               # env ORQESTRA_PROJECT
        environment: str | None = None,           # env ORQESTRA_ENVIRONMENT
        tracing: Tracing | dict | Literal["local", "cloud", "both", "off"] | None = None,
        home: str | os.PathLike | None = None,    # env ORQESTRA_HOME; default ~/.orqestra
        config_file: str | os.PathLike | None = None,   # orqestra.yaml with an `observe:` block
        timeout_s: float = 10.0,                  # for cloud API calls (not for model calls)
        http: HttpTransport | None = None,        # injectable, for tests
        clock: Clock | None = None,               # injectable
        rng: Random | None = None,                # sampling randomness, injectable
    ) -> None: ...
```

| Argument | Meaning and rules |
|---|---|
| `mode="auto"` | cloud if an API key is present, otherwise local |
| `mode="cloud"` | requires a key; `ConfigError("cloud mode needs api_key or ORQESTRA_API_KEY")` at construction |
| `mode="local"` | ignores any key |
| `tracing=None` | take the setting from the config file / environment / defaults (section 8 of `TRACING_USAGE.md`) |
| `home` | folder for the local store and queues; created with user-only permissions; a non-writable folder raises `ConfigError` with the path |

Construction does **no network call**. The first cloud call verifies the key lazily; an invalid key makes cloud methods raise `AuthError` and the cloud exporter go to `degraded` (local keeps working).

Properties and lifecycle:

```python
client.mode            # "local" | "cloud"
client.project, client.environment
client.tracing         # the resolved Tracing object (read-only)
client.home            # Path
client.is_cloud        # bool
client.health() -> ClientHealth
client.flush(timeout: float = 5.0) -> FlushResult
client.shutdown(timeout: float = 5.0) -> None
client.__enter__/__exit__, async: __aenter__/__aexit__
oq.set_default_client(client) / oq.get_default_client() -> Client   # creates a local client lazily if none set
```

```python
class ClientHealth(OrqestraModel):
    mode: str
    store_ok: bool
    store_path: str | None
    exporters: tuple[ExporterHealth, ...]

class ExporterHealth(OrqestraModel):
    name: str
    state: Literal["ok", "degraded", "failing", "disabled"]
    queued: int
    sent: int
    dropped: int
    last_success: datetime | None
    last_error: str | None            # redacted message

class FlushResult(OrqestraModel):
    complete: bool
    pending: dict[str, int]           # exporter name -> spans not sent
```

### 6.2 Tracing helpers

```python
client.trace(*, name=None, kind="custom", capture=None, tags=(), metadata=None) -> decorator
client.span(name, *, kind="custom", input=None, attributes=None, metadata=None) -> context manager yielding ActiveSpan   # sync and async (`with` / `async with`)
client.current_trace_id() -> str | None
client.traceparent() -> str | None      # W3C header value for the active span, to pass to your own services
```

`client.trace` works on sync and async functions; it records the function's arguments as `input` (subject to capture and redaction) and the return value as `output`, and the span name defaults to the function name.

### 6.3 Reading data

Sub-clients, identical in local and cloud mode:

```python
client.traces:   TracesAPI
client.scores:   ScoresAPI
client.sessions: SessionsAPI
client.approvals: ApprovalsAPI        # list/decide pending approvals (local store or cloud inbox)
client.prompts:  PromptsAPI           # Stage 5.3
client.evals:    EvalsAPI             # Stage 7
client.datasets: DatasetsAPI          # cloud (local read-only from files)
client.finetune, client.deployments, client.gateway   # cloud only -> CloudRequired in local mode
```

**`client.traces`**

```python
def list(
    self, *,
    limit: int = 50,                         # 1..1000
    cursor: str | None = None,               # from a previous page
    order: Literal["newest", "oldest", "slowest", "costliest"] = "newest",
    filter: TraceFilter | dict | None = None,
) -> Page[TraceSummary]: ...

def get(self, trace_id: str, *, include_content: bool = True) -> Trace: ...      # TraceNotFound if absent
def get_span(self, trace_id: str, span_id: str) -> Span: ...
def count(self, *, filter: TraceFilter | dict | None = None) -> int: ...
def delete(self, trace_id: str) -> None: ...                  # also deletes its scores; audit-logged in cloud
def delete_user_data(self, user_id: str) -> DeleteResult: ... # traces, scores, memory refs for that user
def export_file(self, trace_id: str, path: str | os.PathLike) -> Path: ...
def import_file(self, path: str | os.PathLike) -> Trace: ...  # into the local store
def tail(self, *, filter=None) -> Iterator[TraceSummary]: ... # live follow (local: polling the store; cloud: SSE)
```

```python
class TraceFilter(OrqestraModel):
    project: str | None = None
    environment: str | None = None
    name: str | None = None                      # exact
    name_contains: str | None = None
    status: SpanStatus | None = None
    tags_all: tuple[str, ...] = ()
    tags_any: tuple[str, ...] = ()
    session_id: str | None = None
    user_id: str | None = None
    run_id: str | None = None
    models: tuple[str, ...] = ()                 # "provider:model" any-of
    min_cost_usd: float | None = None
    max_cost_usd: float | None = None
    min_latency_s: float | None = None
    max_latency_s: float | None = None
    since: datetime | None = None
    until: datetime | None = None
    has_error: bool | None = None
    score: dict[str, Any] | None = None          # {"name": "helpful", "gte": 0.5}
    text: str | None = None                      # substring in input/output previews (only where content is stored)
    metadata: dict[str, Any] | None = None       # exact match on top-level keys
```

```python
class Page(OrqestraModel, Generic[T]):
    items: tuple[T, ...]
    next_cursor: str | None          # None on the last page
    total: int | None                # None when expensive (cloud may omit)
```

Unknown filter keys raise `ConfigError` (a typo never silently returns everything). Dates are interpreted as UTC when naive.

**`client.scores`**

```python
def add(self, *, trace_id: str, name: str, value: float | bool | str,
        span_id: str | None = None, source: str = "api", comment: str | None = None,
        data_type: str | None = None,            # inferred from value if omitted
        metadata: dict | None = None, created_by: str | None = None,
        idempotency_key: str | None = None) -> Score: ...
def list(self, *, trace_id: str | None = None, name: str | None = None, limit: int = 100, cursor: str | None = None) -> Page[Score]: ...
def delete(self, score_id: str) -> None: ...
```

Errors: `TraceNotFound` if the trace is unknown (local) or not yet ingested (cloud returns `202` and retries internally for up to 60 s); `ValueError`-style `ConfigError` if a boolean is sent for a name already used as numeric (data-type mismatch).

**`client.sessions`**: `list(limit, cursor, filter)` and `get(session_id)` returning the session's traces in order, total cost, and first and last time.

---

## 7. Exporters

### 7.1 Protocol

```python
class Exporter(Protocol):
    name: str
    def export(self, spans: Sequence[Span]) -> None: ...        # called on the exporter's own worker thread; may block; may raise
    def flush(self, timeout: float) -> bool: ...                # True if everything was sent
    def shutdown(self, timeout: float) -> None: ...
```

The client wraps each exporter in a **`ManagedExporter`** that provides: a bounded queue (default 10,000 spans), a worker thread, batching (default up to 200 spans or 2 s), retry with exponential backoff and jitter (max 5 tries per batch, then the batch goes to a dead-letter file in `home/deadletter/<exporter>/`), and counters for `ExporterHealth`. If `export` raises, the error is recorded (redacted) and swallowed. When the queue is full the **oldest** spans are dropped and `dropped` increases. Exporters receive spans only after redaction and sampling.

Spans are exported twice in a trace's life when `live=True`: a `running` snapshot, then the final span; exporters must treat `(trace_id, span_id)` as an upsert key. Exporters that cannot upsert (some third-party backends) receive final spans only (set `supports_updates = False`).

### 7.2 Built-in exporters

```python
from orqestra import exporters as ex

ex.local(path="~/.orqestra/traces.db", retention_days=30, max_size_gb=5.0)
ex.orqestra_cloud(api_key=None, base_url=None, batch_size=200, flush_interval_s=2.0, compress=True, queue_size=10_000)
ex.otlp(endpoint, *, headers=None, protocol="http/protobuf",       # or "grpc"
        attributes="otel_genai",                                    # or "openinference"
        service_name="orqestra", resource_attributes=None, timeout_s=10.0, compression="gzip",
        batch_size=512, flush_interval_s=5.0, queue_size=10_000)
ex.langfuse(public_key, secret_key, host="https://cloud.langfuse.com")
ex.langsmith(api_key, project=None, endpoint=None)
ex.console(level="spans", color=True, show_content=False)           # level: "traces" | "spans" | "events"
ex.memory()                                                         # tests: keeps spans in a list
ex.file(path)                                                       # JSON lines, one span per line
```

| Exporter | Notes |
|---|---|
| `local` | the reference copy; always first in order; written synchronously in a small transaction so a crash loses at most the span in flight; `retention_days=None` keeps forever |
| `orqestra_cloud` | wire format in section 9; idempotent; works through proxies; `base_url` for self-hosted |
| `otlp` | maps to OTel GenAI semantic conventions (section 11); `attributes="openinference"` renames attributes for Arize and Phoenix; spans carry the same ids, so a trace in two backends matches |
| `langfuse`, `langsmith` | native APIs, mapping documented in each exporter's module; ids mapped by hash where their id formats differ, with the Orqestra `trace_id` stored in metadata |
| `console` | for development; `show_content=False` by default so a terminal log never prints prompts |
| `file` | append-only JSONL, for offline collection and later `import_file` |

Writing your own:

```python
class MyExporter:
    name = "my-warehouse"
    supports_updates = False
    def export(self, spans): warehouse.insert_many([s.model_dump(mode="json") for s in spans])
    def flush(self, timeout): return True
    def shutdown(self, timeout): ...

client = oq.Client(tracing=oq.Tracing(exporters=["local", MyExporter()]))
```

---

## 8. Local store (SQLite)

File: `<home>/traces.db`, opened with `journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`, `foreign_keys=ON`. One writer thread in the process; readers (the UI, the CLI) open read-only connections. Permissions: user-only. Schema version in `PRAGMA user_version`; migrations are forward-only and run at open under a lock; a newer-than-known version refuses to open with a clear message instead of corrupting.

```sql
CREATE TABLE traces (
  trace_id      TEXT PRIMARY KEY,
  name          TEXT NOT NULL,
  project       TEXT, environment TEXT,
  start_time    TEXT NOT NULL,           -- ISO 8601 UTC
  end_time      TEXT,
  latency_ms    INTEGER,
  status        TEXT NOT NULL,
  session_id    TEXT, user_id TEXT, run_id TEXT,
  tags          TEXT NOT NULL DEFAULT '[]',          -- JSON array
  span_count    INTEGER NOT NULL DEFAULT 0,
  error_count   INTEGER NOT NULL DEFAULT 0,
  model_calls   INTEGER NOT NULL DEFAULT 0,
  tool_calls    INTEGER NOT NULL DEFAULT 0,
  input_tokens  INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
  cached_tokens INTEGER NOT NULL DEFAULT 0, reasoning_tokens INTEGER NOT NULL DEFAULT 0,
  cost_usd      REAL, cost_complete INTEGER NOT NULL DEFAULT 1,
  models        TEXT NOT NULL DEFAULT '[]',
  input_preview TEXT, output_preview TEXT,
  metadata      TEXT NOT NULL DEFAULT '{}',
  updated_at    TEXT NOT NULL
);
CREATE TABLE spans (
  trace_id TEXT NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
  span_id  TEXT NOT NULL,
  parent_span_id TEXT,
  kind TEXT NOT NULL, name TEXT NOT NULL,
  start_time TEXT NOT NULL, end_time TEXT, duration_ms INTEGER,
  status TEXT NOT NULL, error TEXT,                  -- JSON
  agent TEXT, step_id TEXT,
  usage TEXT, cost_usd REAL, cost_is_estimate INTEGER NOT NULL DEFAULT 0,
  content_state TEXT NOT NULL DEFAULT 'stored', content_size_chars INTEGER,
  input TEXT, output TEXT,                           -- JSON
  attributes TEXT NOT NULL DEFAULT '{}', metadata TEXT NOT NULL DEFAULT '{}',
  events TEXT NOT NULL DEFAULT '[]',
  seq INTEGER NOT NULL,                              -- arrival order for stable sorting
  schema_version INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (trace_id, span_id)
);
CREATE TABLE scores (
  score_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
  span_id TEXT, name TEXT NOT NULL, value_num REAL, value_text TEXT, data_type TEXT NOT NULL,
  source TEXT NOT NULL, comment TEXT, created_by TEXT, created_at TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE approvals (...);          -- shared with Stage 4 approvals lifecycle; same db file
CREATE INDEX idx_traces_start    ON traces(start_time DESC);
CREATE INDEX idx_traces_project  ON traces(project, environment, start_time DESC);
CREATE INDEX idx_traces_session  ON traces(session_id, start_time);
CREATE INDEX idx_traces_user     ON traces(user_id, start_time DESC);
CREATE INDEX idx_traces_status   ON traces(status, start_time DESC);
CREATE INDEX idx_spans_trace     ON spans(trace_id, seq);
CREATE INDEX idx_spans_kind_name ON spans(kind, name);
CREATE INDEX idx_scores_trace    ON scores(trace_id);
CREATE INDEX idx_scores_name     ON scores(name, created_at DESC);
CREATE VIRTUAL TABLE trace_text USING fts5(trace_id UNINDEXED, input_preview, output_preview);   -- text filter, only for stored content
```

Behaviour: span upsert is `INSERT ... ON CONFLICT(trace_id, span_id) DO UPDATE`; the `traces` row is recomputed from its spans in the same transaction (summary stays correct after late or repeated writes). Pruning runs at open and daily: delete traces older than `retention_days`, then oldest first while over `max_size_gb`; `VACUUM` is never automatic during a run. Corruption: on `database disk image is malformed` the file is moved to `traces.db.corrupt-<time>`, a fresh store is created, the client logs one clear warning, and tracing continues. The crash test (kill mid-write, reopen, no corruption, completed spans intact) is in `HARDENING.md`.

---

## 9. Cloud wire format (ingest)

Defined here so SDK and server are built against the same contract (server design: `CLOUD_ARCHITECTURE.md`).

**Request:** `POST {base_url}/v1/ingest/spans`

| Header | Value |
|---|---|
| `Authorization` | `Bearer <api_key>` |
| `Content-Type` | `application/json` (or `application/x-ndjson`) |
| `Content-Encoding` | `gzip` (optional) |
| `Idempotency-Key` | hash of the batch's `(trace_id, span_id, seq)` list, so a retried batch is recognised |
| `X-Orqestra-SDK` | `python/<version>` |
| `X-Orqestra-Schema` | span `schema_version` |

**Body:**

```json
{
  "project": "support-prod",
  "environment": "production",
  "sdk": {"name": "orqestra-python", "version": "0.0.0"},
  "spans": [ { "...": "Span.model_dump(mode='json')" } ]
}
```

Limits (server enforces, SDK respects): batch up to 5 MB uncompressed and 1,000 spans; a single span up to 1 MB (larger content must already be truncated by the SDK).

**Responses**

| Status | Meaning | SDK action |
|---|---|---|
| `202` | accepted for processing (`{"accepted": n, "rejected": [{"span_id", "reason"}]}`) | mark sent; log rejected spans (counts) |
| `400` | malformed or schema violation | do not retry; dead-letter the batch; health shows `failing` with the reason |
| `401` / `403` | bad key or no permission | stop sending; `degraded`; cloud methods raise `AuthError` |
| `409` | idempotency key seen | treat as success |
| `413` | too large | split the batch and retry |
| `429` | rate limited, `Retry-After` header | wait, retry |
| `5xx` / timeout | server trouble | exponential backoff with jitter, then dead-letter after the retry limit; resent from dead-letter at next start |

OTLP traces from other frameworks go to `POST {base_url}/v1/otlp/v1/traces` (design: `FRAMEWORK_INTEGRATIONS.md` section 3.1); the same limits and status handling apply, and OTLP's own `partial_success` reports rejected spans.

Other endpoints (same auth): `POST /v1/ingest/scores`, `GET /v1/traces`, `GET /v1/traces/{id}`, `GET /v1/traces/{id}/spans/{span_id}`, `POST /v1/traces/query` (for filters too long for a URL), `DELETE /v1/traces/{id}`, `GET /v1/sessions`, `GET /v1/health`. Project and tenant come from the API key, not the body; a body `project` that disagrees with the key's project is rejected (`403`).

---

## 10. Errors

All derive from the existing error base in `core/errors.py` (exact base class to be confirmed when building) and carry a stable `code`.

| Error | Code | When |
|---|---|---|
| `ConfigError` | `invalid_config` | bad argument, unknown filter key, bad regex, unwritable home |
| `CloudRequired` | `cloud_required` | a cloud-only method in local mode; message names the fix |
| `AuthError` | `auth_failed` | key rejected |
| `TraceNotFound` / `SpanNotFound` | `trace_not_found` | unknown id |
| `StoreError` | `store_error` | local database problem (after one automatic recovery attempt) |
| `ExportError` | `export_failed` | only visible in `ClientHealth`, never raised into your code |
| `PayloadTooLarge` | `payload_too_large` | explicit export of an over-limit trace file |
| `SchemaTooNew` | `schema_too_new` | store or trace file written by a newer SDK |

Tracing never raises into a run. The only tracing exceptions that can reach your code are the ones from *calling the client's own API* (`client.traces.get`, `client.scores.add`, constructor validation).

---

## 11. Mapping to OpenTelemetry (for `ex.otlp`)

`attributes="otel_genai"` (default) follows the OpenTelemetry GenAI conventions as understood on 2026-10-23; those conventions were still evolving, so the mapping lives in one table in code and is checked against the current spec before release.

| Orqestra | OTel span / attribute |
|---|---|
| `Span.kind="model"` | span kind `CLIENT`, name `chat <model>`, `gen_ai.operation.name="chat"` |
| `llm.provider` | `gen_ai.system` / `gen_ai.provider.name` |
| `llm.model` | `gen_ai.request.model`; `gen_ai.response.model` |
| `usage.input_tokens`, `usage.output_tokens` | `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` |
| `llm.finish_reason` | `gen_ai.response.finish_reasons` |
| `llm.temperature`, `llm.max_tokens` | `gen_ai.request.temperature`, `gen_ai.request.max_tokens` |
| messages (capture `full` only) | span events or attributes per current GenAI convention |
| `kind="tool"` | span kind `INTERNAL`, `gen_ai.operation.name="execute_tool"`, `gen_ai.tool.name`, `gen_ai.tool.call.id` |
| `kind="agent"` | `gen_ai.operation.name="invoke_agent"`, `gen_ai.agent.name` |
| `status`, `error` | OTel status `OK`/`ERROR`, `exception` event |
| `session_id`, `user_id` | `session.id`, `user.id` |
| Orqestra-only fields (`routing.*`, `cost_usd`, approvals) | `orqestra.*` attributes, kept so nothing is lost |

`attributes="openinference"` renames the same data to OpenInference names (`openinference.span.kind`, `llm.model_name`, `llm.token_count.*`, `input.value`, `output.value`, `llm.input_messages.*`). The field-coverage test runs for both mappings: every Orqestra field shown on the page must either map or be carried under `orqestra.*`.

---

### 11b. The other direction: reading OTel and OpenInference from other frameworks

Section 11 maps Orqestra spans out. `FRAMEWORK_INTEGRATIONS.md` section 5 maps the same names back in (for example `openinference.span.kind=LLM` to `kind="model"`, `claude_code.llm_request` to `kind="model"`). Both directions share the one attribute table in code, so a field added to the export mapping is also understood on import, and the field-coverage test covers both.

---

## 12. Worked examples with expected results

**12.1 One plain call, local**

```python
import orqestra as oq
client = oq.Client(home="./.orq")                 # local, explicit folder
llm = oq.LLM("openai:gpt-4o-mini", client=client)
r = llm.chat("Say hi in Yoruba.", config=oq.RunConfig(name="greet", tags=["demo"]))

t = client.traces.get(r.trace_id)
assert t.summary.name == "greet" and t.summary.span_count == 1
s = t.root()
assert s.kind == "model" and s.attributes["llm.model"] == "gpt-4o-mini"
print(s.usage.input_tokens, s.usage.output_tokens, s.cost_usd, s.duration_ms)
```

Expected: one trace, one `model` span (root), status `ok`, usage and cost filled (cost `None` if the price is unknown), `llm.attempts == 1`.

**12.2 Retry and fallback**

First provider returns 503, then success on the fallback. Expected: one `model` span; `llm.attempts == 2`; `llm.attempt_log` has two entries (first `status="error"`, `error_code="provider_unavailable"`, second `status="ok"`); span events `retry.scheduled` or `fallback.triggered`; `llm.fallback_used == True`; `llm.model_requested` differs from `llm.model`; duration covers both attempts.

**12.3 Agent with a tool and an approval**

```python
r = agent.invoke("Refund order 5521, 250 NGN",
                 config=oq.RunConfig(name="support-chat", session="user-42", user="usr_4821"))
```

Expected tree (names illustrative):

```
agent  support-chat                      ok      6.8 s
├─ guardrail  input_pii                  ok      12 ms
├─ model      openai:gpt-4o-mini         ok      1.3 s    tool_calls=[lookup_order]
├─ tool       lookup_order               ok      240 ms
├─ model      openai:gpt-4o-mini         ok      1.1 s    tool_calls=[refund]
├─ tool       refund                     ok      4.1 s
│  └─ approval  refund_approval          ok      3.9 s    decision=approved, decided_by=ops@...
├─ model      openai:gpt-4o-mini         ok      0.9 s
└─ checkpoint step-6                     ok      8 ms
```

`summary.cost_usd` equals the sum of the three model spans; `summary.model_calls == 3`; `summary.tool_calls == 2`.

**12.4 Capture off**

`oq.Client(tracing=oq.Tracing(capture="metadata"))`: every span has `input=None`, `output=None`, `content_state="not_stored"`, `content_size_chars` set; timings, tokens, cost, routing, tool names and statuses are present; `tool.arguments` absent.

**12.5 Cloud-only call in local mode**

```python
client.finetune.create(spec)
# CloudRequired: client.finetune.create needs Orqestra Cloud. Set ORQESTRA_API_KEY, or run locally with oq.finetune.run(spec, target="local").
```

**12.6 Incoming trace context (your service calls another traced service)**

```python
cfg = oq.RunConfig(trace_id=incoming_trace_id, parent_span_id=incoming_span_id)
agent.invoke("...", config=cfg)        # spans join the caller's trace
headers = {"traceparent": client.traceparent()}   # pass on to the next service
```

---

## 12b. Evaluators created from the UI or in code (design target)

The trace page's "Add evaluator" screen and the SDK create the same record, so a table column in the page and a function in your repo are one thing.

```python
class EvaluatorSpec(OrqestraModel):
    evaluator_id: str                     # "evl_..." time-sortable
    name: str                             # shown as the column and as the Score name
    kind: Literal["code", "rule", "judge", "remote"]
    template: str | None = None           # "contains_any", "regex", "max_latency", "pii", "judge", ...
    params: dict[str, Any] = {}           # keywords, pattern, limit_s, limit_usd, currency, expected_path, prompt, judge_model
    target: Literal["trace", "model", "tool", "agent"] = "trace"
    run_on: Literal["existing", "new"] = "existing"       # "new" (online evaluation on live traffic) is cloud only
    sample_rate: float = 1.0              # for run_on="new"
    project: str | None = None
    span_name: str | None = None          # optional: only traces that contain a span with exactly this name (case-insensitive); None = every trace
    judge_model: str | None = None        # "provider:model" for kind="judge"; also kept in params for older records

@oq.evaluator(name="reply_names_order", target="trace")   # code evaluators
def reply_names_order(trace: oq.Trace) -> oq.Score: ...

client.evals.create(spec: EvaluatorSpec) -> EvaluatorSpec
client.evals.run(evaluator_or_id, *, filter=None, limit=None) -> EvalRun     # scores traces already stored
client.evals.list() / .get(id) / .delete(id)
client.evals.pause(id) / .resume(id)                                           # a paused evaluator is skipped by run and by online sampling
client.scores.add_many(scores: list[Score], *, project=None) -> AddManyResult  # batch upload of scores computed elsewhere (a notebook, a CSV, another tool)
```

Rules: results are written as `Score` records (section 2.6) with `source="rule"` or `"judge"` and `created_by=<evaluator name>`; a re-run replaces nothing, it appends (latest per name is shown); code evaluators run on the machine that calls `run`, judge evaluators call a model through the client's provider settings and their cost is recorded as an `evaluator` span; `run_on="new"` in local mode raises `CloudRequired`.

Added rules (additive, nothing above changes):

- **Span-name targeting.** With `span_name` set, the evaluator runs only on traces that contain a span with that name, and the score is attached to that span. Traces without it show "not applicable" (a dash), never a pass or a fail, and are left out of the pass rate.
- **Judge connection.** A judge evaluator needs a working model connection. Locally it uses the caller's own provider key from the environment and nothing goes to Orqestra; in Cloud it uses the provider connected once for the workspace, stored encrypted. The create screen has a "Check connection" step that sends one tiny test call and reports connected or the provider's error. Judge calls are traced as `evaluator` spans and their cost counted.
- **Evaluators list page.** One row per evaluator: name, type (code, rule, LLM judge, human), applies to, span filter, runs on (existing or new traces), sample rate (new traces only, Cloud), last run, pass rate (computed from stored scores, with the number of traces behind it), status (active, paused, needs Cloud) and the actions Run now, Pause and Resume. Run now scores stored traces and appends scores; it never edits older scores.
- **Feedback is an evaluation.** Good, Needs work and a label in a span's Feedback tab are stored as `Score(source="user")` records named `Feedback` (value good or needs_work) and `Label` and appear as green human chips next to code and judge results. Feedback is keyed by trace id and span id.
- **Task configuration screen.** Choosing a template opens a full-page "Use Evaluator(s) - Task Configuration": left, Name, Scope (Span or Trace), optional span kind and span name, and the template (for a judge: model picker, LLM parameters, prompt with `{variables}`; for a rule: its setting); right, step 1 "Pick the data to evaluate" (filter, time range, matching spans or traces, select one as the example) and step 2 "Connect the eval to your data" (which field fills each `{variable}`, the prompt filled with the example, and for rules the real pass or fail on the example). Buttons: Save (stored, not yet run, shown as "Never" in the list) and Run Evaluator(s) (scores matching stored data). It opens from the Evaluations tab's empty state and from "Add evaluator" anywhere, with scope and span name pre-filled from the selected span.
- **AI integrations.** Provider keys are added as integrations in a right-hand panel: provider header, API Key (hidden, with show or hide), a link to the provider's key page, Integration Name (numbered, "Anthropic 1"), Test Model Integration (model choice and a Test Integration button that sends one tiny call and shows the provider's own answer or error), Advanced Settings (API base URL, supports function calling, and in Cloud "Available to": whole workspace, only me, or selected projects) and a terms checkbox that must be ticked before Add Integration is enabled. Ollama takes an address instead of a key. One workspace can hold several integrations per provider. The same panel opens from the model menu, from Settings and from Orqy.
- **Model menu in the evaluator.** The Template model control lists each integration with its models, and "Add Provider" opens the integration panel; the new integration is selected automatically. With no integration the control reads "Select a Model" in warning colour and Run Evaluator(s) stays disabled; Save still works.
- **Filter builder.** Step 1 filters the data with chips: pick a field (name, kind, status, input, output, model, latency, cost, or any `attributes.*` present), then an operator (equals, not equals, contains, does not contain, starts with, does not start with, is any of, is none of, is empty, exists; `%` and `_` are wildcards in prefix matches), then a value. Matching results and the example update live.
- **Labels and run settings.** A judge has labels with scores (default pass 1, fail 0) that are appended to the prompt and map the judge's answer to the stored score. Step 3 "Choose how the eval runs" sets the task name, existing data now or new data as it arrives (Cloud, with a sample rate) and a maximum number of items.
- **Judge templates work locally with your own key.** Only agent-as-a-judge, remote evals, assistant authoring and online sampling of live traffic need Cloud. A judge with no connected provider cannot run and shows "Needs provider key".
- **Trace page header.** The drawer has one header row: title, copy, session, actions, then previous or next (with "2 of 15"), Orqy, expand and close. The breadcrumb is not repeated there because the top bar already shows it.
- **Batch upload.** `client.scores.add_many([...])` writes many scores in one call (max 1,000 per call), each validated like `scores.add`; a bad item is reported by index and does not stop the others. Uploading the same `(trace_id, span_id, name, source)` twice appends, like any re-run.

---

## 13. Testing helpers and acceptance tests

```python
from orqestra.testing import capture_traces, FakeCloud

with capture_traces() as cap:                  # in-memory exporter, sampling 1.0, capture full
    await agent.ainvoke("...")
cap.trace                # the Trace
cap.spans.kinds()        # ["agent", "guardrail", "model", ...]
cap.spans.by_name("refund")
cap.contains_secret("sk-")      # False if redaction held

fake = FakeCloud(fail_first=2, status=503)     # local HTTP server speaking section 9 with injectable failures
```

Acceptance tests for Stage 5.1 (each maps to a line in `HARDENING.md`):

1. **Field coverage**: for a mock run of every span kind, every attribute marked R in 2.4 is present; the page's field list (a data file shared with the page) is a subset of spans' fields plus `orqestra.*`.
2. **Round trip**: `Trace.from_json(t.to_json()) == t`; local store write then read returns equal objects.
3. **Builder**: out-of-order, duplicate, missing-end events produce the documented spans; replay is idempotent.
4. **Totals**: summary tokens and cost equal the sum of model spans; unknown cost sets `cost_complete=False`.
5. **Redaction**: secrets in prompt, tool arguments, metadata, error message and traceback never reach `ex.memory()`, `ex.file()`, the store, or the cloud body.
6. **Isolation**: exporter that raises, hangs, or is slow does not change run result or latency by more than a fixed bound; queue overflow drops oldest and counts.
7. **Crash**: kill during write; store reopens; earlier spans intact.
8. **Cloud**: `FakeCloud` with 503, 429, 413 and duplicate delivery: no lost span, no duplicate span, dead-letter replayed on restart.
9. **Concurrency**: 50 parallel runs, no mixed spans; context copied across `asyncio.to_thread` and `oq.copy_context()` threads.
10. **Sampling**: with `sample_rate=0.1` about 10% kept over many runs (seeded `rng`), all errors kept, `RunConfig(sample=True)` overrides.
11. **Config precedence**: per-call, arguments, environment, file, defaults, in that order, each case tested; privacy minimum cannot be loosened.
12. **Offline**: with the network disabled, local mode makes zero outbound connections.

---

## 14. Build order

| Step | Deliverable | Done when |
|---|---|---|
| 1 | `observe/types.py` (section 2) and the field list data file | round-trip and schema tests pass |
| 2 | `SpanBuilder` over the existing events (section 3) | builder tests pass on recorded event logs from the current `LLM` |
| 3 | Redactor, sampler, `Tracing`, `RunConfig` | tests 5, 10 |
| 4 | Local store and `ex.local` (section 8) | tests 2, 7 |
| 5 | `Client` with `traces`, `scores`, `flush`, `health` (local) | tests 6, 11, 12; `LLM(client=...)` works; `r.trace_id` set |
| 6 | Context API, `client.span`, `client.trace` | test 9 |
| 7 | `ex.console`, `ex.file`, `ex.memory`, `capture_traces` | test 1 |
| 8 | Local trace page reads the store (Stage 9) | page shows a real `llm.chat` trace in depth |
| 9 | `ex.otlp` (both mappings) | mapping test against a local collector |
| 10 | `ex.orqestra_cloud` and `FakeCloud`; server side from `CLOUD_ARCHITECTURE.md` phase 1 | test 8 |
| 11 | Agent spans as `oq.Agent` lands (Stage 3) | example 12.3 tree matches |
| 11b | Evaluation chips, tab and Signal rules over stored spans and scores (section 2.8); rules need only the local store | rules produce the issues shown in the prototype from a recorded fixture; each rule has a positive and a negative test |
| 12 | Later layer: foreign spans (steps F1 to F8 in `FRAMEWORK_INTEGRATIONS.md`): optional span fields, mapper interface, OTLP receiver, mappers per framework | fixture replay tests pass; a smolagents or CrewAI run shows in the local trace page |

Steps 1 to 5 need only what exists today (`LLM`, events). From step 5 on, a plain `llm.chat` call is already traceable and viewable.

---

## 15. Open questions

1. `Client` as one class for local and cloud (this file) versus two classes behind a factory. Same methods either way.
2. `LLM(client=...)` versus a global default client only.
3. Store both a `running` snapshot and a final span (`live=True`), or only final spans in v1 (simpler, no live view).
4. `max_spans_per_trace` default (5,000) and whether to roll up very large loops into a single summary span.
5. Whether `Page.total` is always computed locally (cheap) and omitted in cloud.
6. Package layout: `orqestra/observe/` (types, builder, redact, sampler, client, store, exporters) with `oq.Client`, `oq.Tracing`, `oq.Redact`, `oq.RunConfig` re-exported at top level.
7. How the existing `ErrorInfo` and error base classes should be reused for the errors in section 10.
8. Whether `idempotency_key` for ingest should use `seq` (arrival order) or a content hash.
9. Foreign spans: separate `source` columns in SQLite and ClickHouse, or keep inside `attributes` (decide at `FRAMEWORK_INTEGRATIONS.md` step F1; separate columns make filtering by framework cheap).
