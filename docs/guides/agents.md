# Agents

An `oq.Agent` is a model with instructions, tools and limits. You describe it once, then run it as often as you like,
on any provider, from scripts, web handlers or notebooks.

```python
import orqestra as oq


@oq.tool
def find_order(order_id: str) -> dict:
    """Look up an order: the item, what the customer paid, and where it is."""
    return {"item": "blender", "paid_ngn": 25000, "status": "in transit"}


agent = oq.Agent(
    "openai:gpt-4o-mini",
    name="support",
    instructions="You help customers of a Lagos shop. Use the tools for facts. Be brief.",
    tools=[find_order],
    max_cost_usd=0.05,
)

result = agent.run("Where is ORD-1001?")
print(result.output)       # the answer
print(result.cost_usd)     # what the run cost, every model call included
print(result)              # one line per step: the model, each tool call and its result
```

`agent.run` is synchronous. In async code use `await agent.arun(...)`, or simply `await agent(...)`.

Everything the agent does goes through the pieces underneath it, so their rules apply unchanged:

- **Model calls** go through `LLM`: routing, retry, fallback, hooks, and a budget that is reserved before each call.
- **Tool calls** go through the tool executor: argument validation, guards, approvals, timeouts, and the
  [money-safety rules](money_safety.md).

## The answer: `AgentResult`

| Field | What it is |
|---|---|
| `output` | The answer. With `output_type`, it is a validated instance of that type; without one, it is the text. |
| `text` | The answer as text. |
| `messages` | The whole conversation, without system prompts. You can send it again. |
| `new_messages` | What this run added (what a session stores). |
| `steps` | Every model call, with the tools it ran, across every agent. |
| `path` | The agents that ran, in order. |
| `handoffs` | Each handoff, with what was passed on. |
| `stop_reason` | `final` (it answered), `tool` (a tool ended the run), or the limit that stopped it. |
| `usage`, `cost_usd` | Tokens and cost, including agents called as tools. An unknown price is `None`, never `$0`. |

`result.to_dict()` and `result.to_json()` give a JSON summary of the run, for logs or an API response.

## Typed answers and typed input

```python
from pydantic import BaseModel


class Ticket(BaseModel):
    topic: str
    urgent: bool


triage = oq.Agent("openai:gpt-4o-mini", output_type=Ticket)
ticket = triage.run("My blender arrived broken and I need it for a party tonight!").output
print(ticket.topic, ticket.urgent)
```

Some models answer in prose even when asked for JSON. In that case the agent shows the model what was wrong, including
the missing field and the schema, and the model answers again. `output_retries=1` sets how many tries it gets. The
extra call only happens when the first answer is wrong.

`input_type=Case` makes the agent take a `Case` object, or a dict in its shape. The input is checked, then sent to
the model as JSON.

## Instructions that depend on the run, and your own objects (`deps`)

Instructions can be a function of the run, sync or async:

```python
agent = oq.Agent(
    "openai:gpt-4o-mini",
    instructions=lambda ctx: f"You are helping {ctx.deps.customer_name}. Today is {date.today()}.",
)
agent.run("What can I order?", deps=Customer(customer_name="Amaka", phone="0803..."))
```

`deps` is how your application gives a run its own objects: a database handle, the signed-in customer, or a typed state
object. Tools read it as `ctx.deps`:

```python
@oq.tool
def my_orders(ctx: oq.ToolContext) -> list[str]:
    """The customer's recent orders."""
    return ctx.deps.db.orders_for(ctx.deps.phone)
```

`deps` is never sent to the model and never put in events. The model only sees what a tool or your instructions put
into text.

**Typed deps.** Give the agent a `deps_type`, and your editor and type checker know what `ctx.deps` is. Every run
must then be given one, and a run without it (or with the wrong type) is refused before any model call:

```python
@dataclass
class Shop:
    db: Database
    phone: str


@oq.tool
def my_orders(ctx: oq.ToolContext[Shop]) -> list[str]:
    """The customer's recent orders."""
    return ctx.deps.db.orders_for(ctx.deps.phone)       # typed: Shop


agent = oq.Agent("openai:gpt-4o-mini", tools=[my_orders], deps_type=Shop)
agent.run("What did I order?", deps=Shop(db, "0803..."))  # deps=None or deps="x" raises ConfigurationError
```

A handoff target or an agent used as a tool with its own `deps_type` checks the same `deps` when it starts.

## Conversations that continue: sessions and history

```python
agent = oq.Agent(
    "openai:gpt-4o-mini",
    session_store=oq.stores.SQLiteSessionStore("chats.db"),   # survives restarts; one file for every worker
    history=oq.History(max_turns=20),                        # what the model sees; the store keeps everything
)

agent.run("My name is Amaka and I sell shoes.", session="whatsapp:+234803...")
agent.run("What do I sell?", session="whatsapp:+234803...")      # remembers, even after a restart
```

- **Default store.** Without `session_store`, sessions are kept in the process's memory.
- **Nothing is trimmed in storage.** `History` only shapes what the model sees: `max_turns`, `max_tokens` (estimated),
  and `clear_tool_results_after` (replaces old tool results with a short note). It always cuts at whole turns, so a
  tool call is never separated from its result.
- **Simultaneous messages are safe.** Two messages from one customer at the same time take turns in one process.
  Across processes, the store's version check catches the clash, and the second run's turn is added after the first.
  Nothing is lost or interleaved.
- **A failed run saves nothing.**
- **Input guardrails protect the store too.** An input guardrail that redacts a BVN does so before the message is
  stored.

You can also continue without a session: `agent.run([*result.messages, oq.user("And tomorrow?")])`.

### Long conversations: summaries

With `summarize=True`, the turns that `max_turns` or `max_tokens` leave out are not just dropped: a model writes a short
summary of them, and the model sees that summary followed by the recent turns.

```python
history = oq.History(max_turns=10, summarize=True)                                   # the agent's model writes it
history = oq.History(max_turns=10, summarize=True, summary_model="openai:gpt-4o-mini")  # or a cheaper one
```

- **Written once, extended later.** The summary is stored in the session as its own record, next to the messages
  (which are all kept). The next summary builds on the previous one, so a long conversation costs one small model call
  now and then, never a re-read of everything.
- **Its cost counts in the run** (`result.usage`, `result.cost_usd`, and the run's budget).
- **A summary that fails does not lose the turn.** The old turns are left out instead, and a warning is logged.

### Where conversations are kept

| Store | Install | Good for |
|---|---|---|
| `oq.stores.InMemorySessionStore()` (default) | - | tests, one process |
| `oq.stores.SQLiteSessionStore("chats.db")` | - | one machine, any number of processes |
| `oq.stores.PostgresSessionStore("postgresql://...")` | `pip install "orqestra[postgres]"` | many machines |
| `oq.stores.RedisSessionStore("redis://...", ttl=30 * 86400)` | `pip install "orqestra[redis]"` | many machines; conversations that expire |

All four keep the same promises, checked by one shared test suite against real PostgreSQL and Redis servers: a stale
write is refused, twenty simultaneous writers on one conversation lose and interleave nothing, and every message comes
back exactly as stored. The Postgres store creates its two tables on first use (`create_tables=False` if your
migrations own them). Redis keeps each conversation's keys on one cluster slot, and `ttl` forgets a conversation after
that many quiet seconds. Connection strings never appear in errors or `repr`.

## Teams of agents

### Handoffs: pass the conversation to a specialist

```python
billing = oq.Agent(
    name="billing",
    description="Questions about money: what a customer paid, totals, refunds.",   # the front desk reads this
    instructions="You are the billing assistant. Look orders up; never guess an amount.",
    tools=[find_order],
)
desk = oq.Agent("openai:gpt-4o-mini", name="front_desk", instructions="Hand money questions to billing.", handoffs=[billing])

result = desk.run("How much did I pay for ORD-1001?")
print(result.path)      # ('front_desk', 'billing')
```

How a handoff works:

- **The handoff is a tool.** Each target appears to the model as a tool named `transfer_to_<name>`, described by the
  target's `description`.
- **What the target sees.** It sees the whole conversation and its own instructions, plus a note saying who handed over
  and what they passed. Use `oq.handoff(agent, history="none")` to pass only the payload.
- **Typed handoffs.** `oq.handoff(refunds, input_type=RefundCase)`, or `input_type=` on the target, makes the payload a
  checked object. A bad payload goes back to the model as an error it can fix.
- **Models.** A target with no model uses the model of the agent that handed over. A target with its own model uses
  that one.
- **Return trips.** A specialist can hand back to the front desk: `faq.handoffs.append(desk)`. `handoffs` is a plain
  list, so two agents can point at each other.
- **Ping-pong is stopped.** `max_visits` (default 3) and `max_handoffs` (default 10) stop agents passing the
  conversation back and forth forever, with a `HandoffError` that shows the path.
- **Limits cover the whole turn.** `max_cost_usd` on the first agent covers every agent in the run.

### Agents as tools: ask a specialist and keep control

```python
translator = oq.Agent(name="yoruba_translator", description="Translates English into Yoruba.", instructions="Translate. Reply with the translation only.")
writer = oq.Agent("openai:gpt-4o-mini", instructions="Write shop notices in English and Yoruba.", tools=[translator.as_tool()])
```

- **Own conversation.** The called agent runs on its own conversation and does not see the caller's. Its answer comes
  back as the tool result, as JSON when it has an `output_type`.
- **Shared limits.** It runs inside the caller's run: same budget, deadline, cancellation, `deps` and events. Its cost
  appears in the caller's `result.cost_usd`.
- **Failures.** If it fails, the calling model reads the error and can try something else. Running out of budget or
  time stops everything.
- **Shortcut.** An `Agent` placed directly in `tools=[...]` becomes a tool the same way.

## MCP servers

Any [Model Context Protocol](https://modelcontextprotocol.io) server's tools can be given to an agent:

```python
files = oq.mcp.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "./docs"])
remote = oq.mcp.http("https://example.com/mcp", headers={"Authorization": f"Bearer {token}"})

agent = oq.Agent("openai:gpt-4o-mini", tools=[find_order, files, remote])
try:
    agent.run("Which documents mention refunds?")
finally:
    agent.close()            # disconnects; or use `async with agent:`
```

- **Connecting.** The server connects on first use and stays connected for later runs. A dropped connection reconnects
  on the next run.
- **Transports.** `oq.mcp.stdio` runs a local program. `oq.mcp.http` uses Streamable HTTP, with JSON or event-stream
  answers and session headers.
- **Safe by default.** A local program does **not** get your environment, so your API keys stay with you. It gets
  `PATH`, your user folders and proxy settings; pass what it needs in `env={...}`, or set `inherit_env=True`. HTTP
  headers are never shown in logs or `repr`.
- **Same safety rules as your own tools.**
  - A tool the server marks read-only is an ordinary tool. Any other tool is treated as one that changes something
    (the MCP default), so if the server dies mid-call the run stops with `ToolOutcomeUnknownError` instead of
    guessing.
  - If you know a server only reads, pass `side_effects=False`: a crash is then just an error the model reads.
- **Choosing tools.** `only=[...]` and `exclude=[...]` pick tools, `prefix=True` puts the server's name before each tool
  name, and `approve=True` (or a list of names) asks a person before a call.
- **Name clashes** between two sources are reported when the agent starts, not halfway through a run.

[`examples/08_mcp_tools.py`](../../examples/08_mcp_tools.py) includes a tiny MCP server in plain Python, to show it is
just lines of JSON.

**Protocol versions.** The client speaks MCP 2026-07-28, the stateless revision with no handshake and no session: it
asks `server/discover`, and every request carries its version in `_meta`. It also speaks the earlier revisions
(2025-11-25 back to 2024-11-05) with the `initialize` handshake. By default it asks `server/discover` first and falls
back, then remembers the answer for reconnects. That is the same approach as the official Python SDK's `auto` mode.
`protocol="modern"` or `"legacy"` skips the question, which saves up to 10 seconds with an older server that ignores
unknown requests. Tools that ask the user for more input mid-call (2026-07-28 `input_required`) get a clear error; they
are not supported yet. [Spec](https://modelcontextprotocol.io/specification/2026-07-28/changelog), read 2026-12-18.

## Guardrails, permissions and approvals

```python
agent = oq.Agent(
    "openai:gpt-4o-mini",
    input_guardrails=[HideBvn()],          # checked before any model call; can redact or block
    output_guardrails=[NoPromises()],      # checked before the answer is returned or stored
    guards=[oq.CallLimit(max_calls=5)],    # rules for tool calls
    approvals=Manager(),                   # who decides on tools marked needs_approval
)
```

A guardrail is any object with a `name` and an `async check(content, *, stage)` method that returns
`oq.GuardrailResult`. A block raises `GuardrailViolationError`, and every decision is a `GuardrailTriggered` event. The
input guardrails of the first agent apply to the run. The output guardrails of both the first and the last agent apply
to the answer.

## Limits

| Limit | Default | What happens |
|---|---|---|
| `max_rounds` | 10 | Most model calls one agent makes in a run. |
| `max_cost_usd` | none | Most the run may spend, all agents included. Each call reserves its worst case first, so this is never exceeded. Needs models with a known price. |
| `max_repeats` | 3 | Stop when the model repeats the same tool calls with the same results. |
| `max_handoffs`, `max_visits` | 10, 3 | Stop agents handing work around forever. |
| `tool_timeout` | 60 s | For tools that set no timeout of their own. |
| `timeout=` on a run | none | Seconds the whole run may take. |

By default a limit raises. With `on_limit="return"` you get the partial result instead, and `stop_reason` says which
limit was hit.

## Streaming and many inputs

```python
for item in agent.stream("Where is ORD-1001?"):
    if isinstance(item, oq.TextDelta):
        print(item.text, end="")

results = agent.batch(["Where is ORD-1?", "Where is ORD-2?"], max_concurrency=5)
```

A stream yields the model's text as it is written, a `ToolExecution` after each tool call, and a `HandoffOccurred` at
each handoff. `stream.result` holds the full result once the stream is read. `batch` returns results in input order;
a failed input gives its exception in its place, unless `return_exceptions=False`.

## Watching a run live

```python
with oq.observability.ConsoleView(llm):
    result = agent.run("What changed in African mobile money in 2026?")
```

`ConsoleView` draws the run in the terminal (with `rich`) as it happens:
- which agent is working, and which agent asked it;
- each model call (provider, model, messages, tools), the text it streams back, then its time, tokens and cost
  ("cost unknown" when the model has no price; never shown as zero);
- every tool call with its arguments and its output (clipped to `max_lines`);
- a specialist's answer going back to the agent that asked;
- retries, fallbacks, approvals, guardrails and budget warnings;
- a table of model calls, tool calls, tokens and cost per agent at the end.

Options:
- `text=False` hides streamed text.
- `reasoning=True` shows readable reasoning when the model streams it.
- `arguments=False` and `outputs=False` hide tool details.

While a view is watching, agents stream their model calls so the text appears as it is written. Without a view they
do not, and nothing extra is emitted.

The view is an exporter: it reads the same events (`llm.bus`) a trace exporter will. Your own exporter plugs into the
same seam with `oq.observability.watch(llm, exporter)`: any object with `wants_text`, `export(event)` and
`shutdown()`.

## Stored traces

```python
from orqestra.observability import SQLiteTraceStore, OTLPExporter

tracer = oq.observability.trace(llm, SQLiteTraceStore("traces.db"))   # offline, no account
tracer = oq.observability.trace(llm, OTLPExporter.langsmith())         # or .arize(), .phoenix(), or any OTLP endpoint
```

Every run becomes a tree of spans: the agent, each model call (model, tokens, cost, or "unknown" when there is no price),
each tool call (arguments and output), and an agent used as a tool nested under the call that ran it. Before anything is
stored, keys are masked by name (`api_key`, `authorization`...) and by shape (`sk-...`, `AIza...`, bearer tokens).
Export runs on a background thread: a slow or failing exporter never slows or breaks a run. If it falls behind, spans
are dropped and counted (`tracer.dropped`).

Read them in the terminal with `orqestra traces list` and `orqestra traces show <id>` (`--db traces.db`). With no
exporter given, `trace(llm)` follows `telemetry:` in `llm.yml`. The OTLP payload is tested offline. It has not been
sent to LangSmith, Arize or Phoenix yet.

### What a trace keeps, and the trace UI

```python
tracer = oq.observability.trace(
    llm, SQLiteTraceStore("traces.db"),
    project="support-bot", environment="production", tags=["whatsapp"],
    capture="full",            # ask for content explicitly: production keeps none by default
)
agent.run("...", session="customer-42")   # runs with one session are shown together as a conversation
```

`capture="full"` stores each model call's messages, tools, settings and reply, masked like everything else and cut at
20,000 characters per value. `capture="metadata"` keeps timings, tokens, cost, status and names, and no prompts. Left
out, it is `"full"` only in development (no `environment`, or `"development"`, `"dev"`, `"local"`, `"test"`) with every
sink on this machine, and `"metadata"` otherwise, so customer content is not stored in production or sent to a remote
OTLP backend unless you ask for it. Several LLMs can share one event bus (`oq.LLM(..., bus=bus)`); trace the bus
and a team on three providers is still one trace.

Open them in a browser, offline:

```bash
orqestra ui --db traces.db          # http://127.0.0.1:7860
```

You get projects, a searchable trace list, each trace as a span tree with a waterfall, and every model call's full
messages. Retries, fallbacks and routing reasons are shown. Approvals, handoffs and guardrails appear as spans, and
sessions appear as conversations. There is cost and usage per model, tool and agent, and you can add scores
(`store.add_score(trace_id, "helpful", True)` from code). The page refreshes while runs happen. It listens on
127.0.0.1 only unless `--host` says otherwise; traces hold prompts and replies.

## A tool that ends the run

```python
@oq.tool(ends_run=True)
def final_answer(answer: str, confidence: float) -> str:
    """Give the final answer."""
    return answer
```

When the model calls it successfully, the run ends there, and the tool's result is the answer. A failed call does not
end the run: the model sees the error and tries again.

## A real example

[`examples/09_travel_agent.py`](../../examples/09_travel_agent.py) is a travel-weather assistant on live data: it
finds a town (Open-Meteo), gets its forecast, asks a guide agent that reads Wikipedia, returns a typed trip card, then
answers a follow-up on the same session. Its tools share one HTTP client through typed `deps`. It ran unchanged on
OpenAI, Gemini and Together for Mombasa, Cape Coast and Kigali for $0.001 to $0.006 a conversation.

[`examples/10_research_desk.py`](../../examples/10_research_desk.py) is a research desk. An editor asks a web
researcher (the provider's own web search, or `oq.toolkit.web_search`) and a paper scout (arXiv), then writes a cited
report. It shows the whole run live in `ConsoleView` (`--quiet` turns the view off). Each key point is checked against
the sources the tools really returned. Live on OpenAI gpt-4o-mini (2026-12-18), it took about 30 seconds and cost
$0.0138, and 4 of 4 key points were backed by returned sources.

If HTTPS calls in your own tools fail with `CERTIFICATE_VERIFY_FAILED` (an antivirus or a company network inspects
HTTPS), pass `verify=oq.tools.system_trust()` to `httpx2` (or `httpx`): it trusts what your computer trusts, as a browser does.

## Runs that wait for a person, and survive a crash

```python
agent = oq.Agent(llm, tools=[pay], checkpointer=oq.stores.SQLiteCheckpointer("runs.db"),
                 idempotency=oq.stores.SQLiteIdempotencyStore("runs.db"))

result = agent.run("Pay Ada NGN 5,000.", run_id="pay-ada")
if result.paused:                                    # pay needs approval and no one is there to answer
    waiting = result.pending_approvals[0]            # .tool_name, .arguments, .approval_id

# hours or days later, in any process with the same database:
done = agent.resume("pay-ada", approvals={waiting.approval_id: True})   # or False, or an ApprovalDecision
```

With a checkpointer, the run is saved after every tool round. An approval with no handler pauses the run instead of
failing. A handler can also raise `ApprovalDeferred` to pause. `agent.runs(status="paused")` lists what waits.

Resuming continues from the last saved round. A side-effecting tool that already ran is not run again (the
idempotency store remembers it). Before anyone is asked, the call is checked against the tool's schema, so nobody
approves a call that cannot run. A changed call (`ApprovalDecision(decision="modified", arguments=...)`) is checked
the same way. If the approved tool ends the run (`ends_run=True`), its result is the answer.

[`apps/insight_desk`](../../apps/insight_desk) uses all of this: a brief is published only after a person approves it,
possibly from another process.

## Not built yet

Postgres checkpointer, replay and fork from any step, and flows (several agents in a fixed order).
