# Orqestra agent harness: how it will look when fully built

**Status: design target, not built code.** Everything below is the intended public API, written to match `ROADMAP.md` (Stage 3 "Deep-agent building blocks" and "Context management", Stage 4 durability, Stage 5.2 guardrails, Stage 6.5 memory, Stage 8 sandbox). Names and arguments may change while building. Nothing here has been run. What exists today: `LLM`, `@oq.tool`, `ToolExecutor`, approvals, guardrails, budget, events.

**Document set** (read in this order): `ROADMAP.md` (what and when) · `TOOLKIT_USAGE.md` (toolkit and Agent signature, naming) · `HARNESS_USAGE.md` (deep-agent harness) · `TRACING_USAGE.md` (client, traces, local and cloud, how to use) · `TRACING_REFERENCE.md` (every type, argument, store schema, wire format) · `CLOUD_ARCHITECTURE.md` (cloud design) · `FRAMEWORK_INTEGRATIONS.md` (observe and deploy agents built with other frameworks, later layer) · `HARDENING.md` (what must be tested before each gate). Where two files disagree, `ROADMAP.md` wins and the other file gets fixed.

The harness has four parts, the same four you listed:

| Part | What it gives the agent | Section |
|---|---|---|
| Execution environment | files, code interpreter, sandbox | 2, 8 |
| Context manager | skills, memory, summarization, offloading, prompt caching | 4, 5, 6 |
| Delegation | planning, subagents | 3, 7 |
| Steering | human in the loop, guardrails, permission modes | 9 |

Section 10 covers surviving crashes. Section 11 puts everything into one agent.

## Naming: this file versus the settled `Agent` signature

`TOOLKIT_USAGE.md` section 24 is the settled signature. This file follows it and only adds optional arguments. Where an example here looks different, read it as follows (all four are open questions 25 to 28 at the end of `TOOLKIT_USAGE.md`):

| In this file | Settled name or rule | Note |
|---|---|---|
| `model="openai:gpt-5"` | `llm=` (an `LLM` with routing, retry, fallback) | `model="provider:name"` (the same string form `LLM(model=...)` already takes, for example `"openai:gpt-4o-mini"`) is a proposed shorthand that builds an `LLM` for you. `llm=` keeps working unchanged |
| `output_type=` | `output_type=` | already used here |
| `checkpointer=oq.checkpointers.sqlite(...)` | same | already used here |
| `agent.invoke(...)` / `await agent.ainvoke(...)` / `await agent(...)` | `invoke` (sync), `ainvoke` (async), call syntax (async, same as `ainvoke`) | section 16 |
| `oq.Sandbox.docker(...)` | same (`TOOLKIT_USAGE.md` section 8) | already used here |
| `oq.agents.deep(model=...)` | `oq.agents.deep(llm, tools=...)` (`TOOLKIT_USAGE.md` section 10) | `llm` is the first positional argument; `model="provider:name"` is the proposed shorthand |
| `from orqestra.files import ...` | `oq.files.MemoryFiles` etc. | both spellings point to the same classes; `oq.*` is the one to show in docs |
| `budget=oq.Budget(max_cost_usd=...)`, `limits=oq.Limits(max_steps=...)` | `max_cost_usd=`, `max_rounds=` | the short arguments stay. `budget=` and `limits=` are proposed optional objects for the extra limits (tokens, time, handoffs); if both are given, the stricter wins |
| `context=oq.Context(...)` | `history=oq.History(max_tokens=, summarize_older=)` | `History` stays for the simple case. `Context` is the larger object (offload, clearing, compaction, cache). `History(summarize_older=True)` is shorthand for a default `Context` compaction. Passing both is an error that says which to use |

## Which one do I use: `oq.Agent` or `oq.agents.deep`?

There is one engine: `oq.Agent`. `oq.agents.deep(...)` is not a second kind of agent. It is a shortcut that returns an `oq.Agent` with the long-task features already switched on (planning, in-memory files, subagents, offloading, compaction, cache-friendly prompt). It does nothing you could not do by passing the same arguments to `oq.Agent`.

| Your agent | Use |
|---|---|
| Answers in a few steps: support bot, FAQ, order lookup, a single approval-gated action | `oq.Agent(...)`. Nothing extra is added, so it is cheap and predictable |
| Works for many steps or minutes: research, report writing, coding, data analysis | `oq.agents.deep(...)` to start, with the defaults |
| You want deep features but need to control each one (your own file backend, your own compaction model) | `oq.agents.deep(..., files=..., context=...)`: any argument you pass replaces the preset's default |
| You want to see exactly what is on | `oq.Agent(...)` with every argument written out (section 11) |

Rule of thumb: start with `oq.Agent`. When a run gets long enough that the context fills or you want a plan and files, switch to `oq.agents.deep`. The result type, tracing, approvals, budgets and resume work the same on both. Sections 2 to 10 describe the arguments, and they apply to both.

---

## 1. The smallest deep agent

```python
import orqestra as oq

agent = oq.agents.deep(
    model="anthropic:claude-sonnet-5-5",
    instructions="You are a careful research assistant. Plan first. Save notes to files.",
    tools=[oq.toolkit.web_search, oq.toolkit.read_page],
)

result = agent.invoke("Compare the free tiers of three hosting providers.")   # sync; use await agent.ainvoke(...) in async code

print(result.text)
print(result.cost_usd, result.status)      # status: completed | waiting | failed ...
```

`oq.agents.deep(...)` is a preset. It is an ordinary `oq.Agent` with these switched on:

- planning tool (`write_todos`)
- in-memory filesystem tools
- subagent tool (`task`)
- default context management (offloading, compaction, cache-friendly layout)
- safe defaults for limits

Everything the preset sets can be changed. Section 11 shows the same agent written out with nothing hidden.

---

## 2. Filesystem: where the agent keeps its work

**What it does.** Long tasks do not fit in the prompt. The agent writes notes, drafts and large results to files, then reads back only what it needs. Files live in a `FileBackend`, so the same tools work in memory, on disk, in a database, or in a sandbox.

```python
from orqestra.files import MemoryFiles, LocalFiles, DatabaseFiles, SandboxFiles, CompositeFiles

# 1. Memory (default). Lives inside the run state, saved with every checkpoint.
files = MemoryFiles()

# 2. A real folder, confined. The agent cannot read outside it.
files = LocalFiles("./workspace", max_file_bytes=2_000_000, max_files=500)

# 3. Database, per tenant. Survives anything, shared between runs.
files = DatabaseFiles(url="postgresql+asyncpg://...", namespace=lambda ctx: f"tenant/{ctx.tenant_id}")

# 4. Composite: route by path prefix.
files = CompositeFiles({
    "/scratch/": MemoryFiles(),                                   # throwaway
    "/memory/":  DatabaseFiles(url=DB_URL, namespace="agent-notes"),  # kept forever
    "/work/":    SandboxFiles(sandbox),                           # real files for code
})

agent = oq.Agent(name="researcher", model="openai:gpt-5", files=files)
```

**The tools the model sees** (names are the same on every backend):

| Tool | Does |
|---|---|
| `ls(path)` | list a folder |
| `read_file(path, start=1, limit=200)` | read lines; large files are read in pieces |
| `write_file(path, content, overwrite=False)` | create; refuses to replace unless `overwrite=True` |
| `edit_file(path, old, new)` | exact replace; fails if `old` is not found exactly once |
| `glob(pattern)` | find files by name |
| `grep(pattern, path)` | search inside files |

**Rules that are enforced in code, not in the prompt:**

- Every path is resolved against the backend root. `../../etc/passwd` and symlink tricks are refused.
- Overwriting needs `overwrite=True`, or an approval rule (section 9).
- File size and file count caps. A write over the cap returns an error the model can read.
- Every file change is an event in the trace (path, size, hash), so you can replay what the agent wrote.
- Files in `MemoryFiles` are part of checkpointed run state: kill the process, resume, the files are still there.

**Using it yourself.** You can read and write the same files from your code:

```python
await files.write("/work/report.md", "# Draft\n")
text = await files.read("/work/report.md")
paths = await files.glob("/work/**/*.md")
```

---

## 3. Planning: the to-do list the agent keeps

**What it does.** The agent writes a plan, ticks items off, and revises it when it learns something. This keeps long runs on track and gives you a live progress view.

```python
agent = oq.Agent(
    name="researcher",
    model="openai:gpt-5",
    planning=True,                      # adds write_todos
)

result = await agent("Research how three banks handle POPIA for AI.")

for item in result.state.todos:
    print(item.status, item.text)       # pending | in_progress | done | dropped
```

The model calls `write_todos` with the whole list each time. The plan is stored in run state, so it survives crashes, appears in the trace, and a UI can stream it:

```python
async for event in agent.astream("..."):
    if event.type == "todos.updated":
        render_checklist(event.todos)
```

Control it:

```python
oq.Planning(
    max_items=15,
    require_plan_first=True,            # refuse other tools until a plan exists
    reminder_every=8,                   # every 8 turns, the current plan is re-shown to the model
)
```

Planning is deliberately dumb: it is a tool and a state field. The value is that the plan is visible, checkpointed and traceable, not that the model "thinks harder".

---

## 4. Skills: instructions loaded only when needed

**What it does.** A skill is a folder of instructions for one kind of task. Only its name and one-line description sit in the prompt. When the model decides it needs the skill, it calls `load_skill("name")` and gets the full text. Ten skills cost ten lines of prompt, not ten pages.

Folder layout:

```
skills/
  popia-review/
    SKILL.md              # required
    checklist.md          # optional files the skill refers to
    redact.py             # optional script (runs only in a sandbox)
  citation-style/
    SKILL.md
```

`skills/popia-review/SKILL.md`:

```markdown
---
name: popia-review
description: Review a document or system against South Africa's POPIA. Use when the task mentions personal information, consent, or breach reporting.
version: 1.2.0
---

# POPIA review

1. List every kind of personal information found (see checklist.md).
2. For each, state the lawful basis. If none is given, flag it.
3. Check for cross-border transfer and say which condition applies.
4. Output a table: item, basis, risk, fix.
```

Using skills:

```python
agent = oq.Agent(
    name="compliance",
    model="anthropic:claude-sonnet-5-5",
    skills=oq.skills.from_dir("./skills"),          # or from_package("acme_skills"), or the cloud registry
)

result = await agent("Review this onboarding form for POPIA problems: ...")
print(result.trace.skills_loaded)   # [("popia-review", "1.2.0")]
```

**What the prompt contains** (built by Orqestra, you do not write this):

```
Available skills (load with load_skill when relevant):
- popia-review: Review a document or system against South Africa's POPIA...
- citation-style: Format citations in the house style...
```

**Rules:**

- A skill is not loaded until the model asks. The load is a traced event with the skill version.
- Two skills with the same name fail at build time. Asking for a missing skill returns a clear error to the model.
- Scripts inside a skill run only inside a `Sandbox`. With no sandbox configured, they refuse.
- A skill from a source you did not configure (for example fetched from the web) is tagged untrusted and cannot grant tools or approvals.

---

## 5. Context management: keeping long runs small, cheap and correct

Long agents die when old tool output fills the window. Five mechanisms work together. All are on by default in `oq.agents.deep`, and all can be set explicitly:

```python
agent = oq.Agent(
    name="researcher",
    model="anthropic:claude-sonnet-5-5",
    files=LocalFiles("./workspace"),
    context=oq.Context(
        max_tokens=150_000,                 # your working budget, below the model's real limit
        reserve_for_output=8_000,
        near_limit_at=0.8,                  # fires ContextNearLimit
        offload=oq.Offload(over_tokens=4_000, preview_tokens=300),
        clear=oq.ClearOldResults(after_turns=10, keep_last=4),
        compaction=oq.compaction.Summarize(
            model="openai:gpt-5-mini",      # a cheap model does the summary
            trigger=0.8,
            keep_last=6,
            keep=["system", "plan", "pending_approvals"],
        ),
        cache=oq.Cache(),                   # cache-friendly prompt layout
    ),
)
```

### 5.1 Offloading big results to files

A web page, a database dump or a long file can be 30,000 tokens. The model rarely needs all of it.

What happens when a tool result is larger than `over_tokens`:

1. The full result is saved exactly, to `/offload/<run>/<call-id>`.
2. The model sees only a preview, the size, and where the rest is:

```
[Result saved to /offload/run_8f2/call_17 (31,204 tokens). Preview of the first 300 tokens:]
Hosting free tiers, September 2026 ...
[End of preview. Use read_file(path, start, limit) or grep(pattern, path) to read more.]
```

3. If the model needs something later, it calls `grep` or `read_file` on that path. That read is a normal tool call: counted in the budget and traced.

Rules: the stored copy is never trimmed. The preview is labelled as a preview. Untrusted tagging carries over, so an injected instruction inside an offloaded page is still treated as data when read back. A tool can opt out or lower its threshold:

```python
@oq.tool(max_result_chars=20_000, context_offload=oq.Offload(over_tokens=1_500))
async def run_sql(query: str) -> list[dict]: ...
```

### 5.2 Clearing old results

After `after_turns` turns, a result that was already offloaded or is no longer needed is replaced by a one-line stub:

```
[cleared: web_search("hosting free tier") returned 8 results; saved at /offload/run_8f2/call_03]
```

The tool call and its stub stay paired, so a provider never sees a tool call without a result. Per tool you can say `context_keep="always"` (never clear), `"recent"` (default) or `"stub"` (clear quickly).

### 5.3 Compaction (summarization)

When the window passes `trigger` (80% here), Orqestra summarizes the older part of the history and keeps the last `keep_last` turns word for word.

Order of operations, chosen so a crash cannot lose anything:

1. Save the full old history to `/history/<run>/<n>.md`.
2. Ask the summary model for a summary that must contain: the goal, decisions made, open tasks, file paths, ids and numbers still needed, and everything a person approved or rejected.
3. Replace the old messages with the summary (a message marked as a summary).
4. Record a `ContextCompacted` event: tokens before, tokens after, summary model, cost.

If the summary call fails, the old history is kept, a warning is recorded, and the run continues. If the process dies between steps 1 and 3, the history is still valid on resume.

Other policies:

```python
oq.compaction.Truncate(keep_last=20)              # drop old turns, no summary, cheapest
oq.compaction.SlidingWindow(tokens=60_000)        # keep the newest N tokens
oq.compaction.Summarize(...)                      # shown above
```

Compaction never splits a tool call from its result, never removes the system prompt, and never removes a pending approval.

### 5.4 Prompt caching

Providers charge much less for a prompt prefix they have seen recently. Orqestra builds prompts in a fixed order so the prefix stays identical between calls:

```
1. system prompt                 (stable)
2. tool definitions, sorted      (stable)
3. skill index                   (stable)
4. long-term memory block        (changes rarely)
5. conversation                  (grows)
```

Nothing that changes every call (time, random ids, counters) goes in 1 to 3. Compaction and clearing happen in batches, not each turn, so the cached part is not rewritten every call.

Per provider this maps to:

- Anthropic: `cache_control` breakpoints on the system block, the tools, and the last stable turn.
- OpenAI: automatic prefix caching (keep the prefix identical).
- Gemini: implicit and explicit caching.

You see the effect in the result:

```python
u = result.usage
print(u.input_tokens, u.cache_read_tokens, u.cache_write_tokens)
print(result.cost_usd)            # cache reads and writes priced separately
print(result.trace.cache_hit_rate)
```

### 5.5 Recovery and monitoring

```python
@agent.on("context.near_limit")
async def warn(ev):
    print(f"context {ev.fill:.0%} full, {ev.tokens} tokens")

@agent.on("context.compacted")
async def log(ev):
    print(f"compacted {ev.tokens_before} -> {ev.tokens_after}, cost {ev.cost_usd}")
```

If the provider returns "context too long", Orqestra compacts once and retries, instead of failing the run.

---

## 6. Memory: facts that outlive a run

**What it does.** A `Session` keeps what was said in a conversation. **Memory** keeps what is known about a user or a topic across conversations. They are separate stores with separate rules.

Types:

- **facts**: stable details ("prefers answers in French", "company is a Nigerian logistics firm")
- **episodes**: what happened in past runs, with the outcome
- **procedures**: what worked, which can become a skill later

```python
from orqestra.memory import Memory, PostgresMemory

memory = PostgresMemory(url=DB_URL, embedder="openai:text-embedding-3-small")

agent = oq.Agent(
    name="assistant",
    model="openai:gpt-5",
    memory=oq.MemoryConfig(
        store=memory,
        read=True,                          # adds the recall tool
        write=True,                         # adds the remember tool
        require_approval_to_write=False,    # True: a person approves every new memory
        max_in_context_tokens=800,
    ),
)

await agent("My company ships across Lagos and Accra. Remember that.", user="user-42")
# later, a different conversation:
r = await agent("Which cities do I ship to?", user="user-42")
```

Direct control from your own code:

```python
await memory.add(user="user-42", kind="fact", text="Ships across Lagos and Accra", source="run_8f2")
hits = await memory.search(user="user-42", query="delivery cities", k=5)
await memory.forget(user="user-42", id=hits[0].id)
await memory.forget_user("user-42")        # deletes every memory and derived summary for the user
```

Each memory stores source run, time, confidence and owner. When two facts conflict, both are kept with dates and the newer one wins on read.

**Safety rules:** a memory is shown to the model as a "remembered fact", never as an instruction. Memory for one tenant is never searched for another. Memory is added to the prompt after the stable prefix (section 5.4), capped in size.

---

## 7. Subagents: delegation with their own context

**What it does.** A subagent is a separate agent with its own context window. The parent hands it a task and receives only the result. A subagent can read 40 pages and the parent sees one paragraph and a file path, so the parent's window stays small.

```python
class Findings(oq.BaseModel):
    summary: str
    sources: list[str]
    notes_path: str

web_researcher = oq.Agent(
    name="web_researcher",
    description="Searches the web on one narrow question and returns sources.",
    model="openai:gpt-5-mini",
    tools=[oq.toolkit.web_search, oq.toolkit.read_page],
    output_type=Findings,
)

lead = oq.Agent(
    name="lead",
    model="anthropic:claude-sonnet-5-5",
    planning=True,
    files=LocalFiles("./workspace"),
    subagents=[web_researcher],              # the model gets a task(agent, instruction) tool
)
```

The model calls `task(agent="web_researcher", instruction="What are Render's free tier limits?")`. Several `task` calls in one turn run in parallel:

```python
oq.Subagents(
    [web_researcher],
    max_parallel=4,
    max_depth=2,                  # a subagent may not spawn without limit
    share_files=True,             # same filesystem, so they can hand over files
    inherit_budget=True,          # their cost counts in the parent's Budget
)
```

Two other ways to hand over work:

```python
tool = web_researcher.as_tool()                 # the specialist as a plain tool of another agent
lead = oq.Agent(..., handoffs=[oq.handoff(billing_agent, history="summary")])  # transfer control
```

Use `as_tool()` / `task` when the parent stays in charge and wants a result. Use a handoff when the specialist should take over the conversation. A handoff carries a typed payload, validated on both sides.

The trace shows the parent span with each subagent as a child span, plus tokens and cost per subagent.

---

## 8. Sandbox and code interpreter

**What it does.** Lets the agent run code and shell commands without touching your machine. Without a sandbox, code tools refuse to run. They never fall back to running on the host.

```python
sandbox = oq.Sandbox.docker(              # same constructor style as TOOLKIT_USAGE.md section 8
    image="orqestra/python:3.12",
    cpu=1, memory="1g", timeout="60s",
    network=False,                        # or network=["pypi.org"] for an allow-list
    per="run",                            # "run" | "user"
)
# other backends: oq.Sandbox.e2b(...), oq.Sandbox.daytona(...)

agent = oq.Agent(
    name="analyst",
    model="anthropic:claude-sonnet-5-5",
    sandbox=sandbox,
    tools=[oq.toolkit.run_python, oq.toolkit.bash],
    files=SandboxFiles(sandbox),          # file tools now act inside the sandbox
)

result = await agent("Load /work/sales.csv and plot monthly revenue by country.")
```

**Code interpreter behaviour.** `run_python` keeps variables between calls in one session, so the model can load data once and keep working. It returns text output, files and images, with output size caps:

```
call 1: df = pd.read_csv("/work/sales.csv"); df.shape       ->  (48210, 7)
call 2: df.groupby("country").revenue.sum()                  ->  table
call 3: plt.savefig("/work/revenue.png")                     ->  file: /work/revenue.png
```

Outputs are written to the file backend, so they appear in `result.files`:

```python
png = await result.files.read_bytes("/work/revenue.png")
```

**Rules:** no host access, network off by default, secrets never copied in, each call has a timeout, cost and runtime are recorded per call. After a crash, the sandbox is reused where the backend allows it, otherwise it is rebuilt from saved files (kernel variables are lost, files are not; design your tasks so the model saves results to files).

---

## 9. Steering: human in the loop, guardrails, permission modes

### 9.1 Approvals (human in the loop)

```python
@oq.tool(needs_approval=True, side_effects=True, idempotent=False)
async def refund(order_id: str, amount: float) -> str:
    """Refund an order."""
    ...

agent = oq.Agent(
    name="support",
    model="openai:gpt-5",
    tools=[refund],
    approvals=oq.Approvals(
        handler=my_handler,                         # how a person is asked (webhook, Slack, UI)
        rules=[
            oq.approve_if(tool="refund", when=lambda a: a["amount"] > 100),   # inspect arguments
            oq.always_allow(tool="lookup_order"),
        ],
        max_wait="3d",
        on_expire="reject",                         # fail closed
    ),
    checkpointer=oq.checkpointers.sqlite("runs.db"),  # needed so a run can wait days
)

result = await agent("Refund order 5521, 250 NGN", run_id="run-1")
print(result.status, result.waiting_for)   # waiting [ApprovalRequest(tool="refund", amount=250...)]
```

The process can now exit. Days later, in a different process:

```python
await agent.decide("run-1", request_id=..., decision="approve", edited_arguments={"amount": 120},
                   approver="manager@acme.com", reason="Partial refund")
result = await agent.resume("run-1")       # continues at the exact step; the refund runs once, with 120
```

A rejection with a reason goes back to the model, which offers an alternative. An approval after expiry is refused. Every request, decision and resume is an event with approver, time and reason.

### 9.2 Guardrails

```python
agent = oq.Agent(
    ...,
    input_guardrails=[oq.guards.PromptInjection(), oq.guards.PII(redact=True)],
    output_guardrails=[oq.guards.Grounded(), oq.guards.NoSecrets()],
)

@oq.guardrail(stages=["output"])
def no_competitor_names(text: str) -> bool:
    return "AcmeRival" not in text
```

Tool guardrails check what goes into a tool and what comes out before the model sees it:

```python
@oq.tool(input_guardrails=[oq.guards.AllowedHosts(["api.acme.com"])],
         output_guardrails=[oq.guards.InjectionScan()])
async def http_get(url: str) -> str: ...
```

A tripped guardrail raises `GuardrailTripped` (which guard, why), stops the run, and is recorded in the trace.

### 9.3 Permission modes

One switch over approvals, for coding-style agents:

```python
agent = oq.Agent(..., permission_mode="plan")      # may read and plan; every write/exec is refused
agent = oq.Agent(..., permission_mode="ask")       # asks before edits and commands
agent = oq.Agent(..., permission_mode="auto")      # runs freely inside its guardrails and budget
```

### 9.4 Limits

```python
agent = oq.Agent(
    ...,
    budget=oq.Budget(max_cost_usd=2.00, max_tokens=500_000),
    limits=oq.Limits(max_steps=60, timeout="20m", max_handoffs=6),
)
```

When a limit is hit, the run stops with a clear reason and returns what it has (a partial result), not a crash.

---

## 10. Durability: surviving crashes and long waits

```python
agent = oq.Agent(
    ...,
    checkpointer=oq.checkpointers.postgres(DB_URL),    # sqlite(...) for development
)

result = await agent("Research ...", run_id="run-7")
```

State is saved after every step: messages, plan, files, subagent progress, pending approvals, and budget used. If the process is killed:

```python
result = await agent.resume("run-7")        # continues from the last completed step
```

Guarantees (these are the Stage 4 exit gates):

- Kill the process mid-run, restart, resume: the run finishes without redoing completed steps.
- A tool with side effects does not run twice for the same step (idempotency keys).
- A run can wait on an approval for days with no process alive, and resume at the exact step.
- Waiting time does not count against the run `timeout`. `max_wait` applies instead.
- If the agent definition changed (different instructions or tools), resume is refused with a clear message unless you declare a migration.

Check runs:

```python
run = await agent.get_run("run-7")
print(run.status, run.step, run.cost_usd, run.waiting_for)
```

---

## 11. Everything together: a research agent

```python
import orqestra as oq
from orqestra.files import CompositeFiles, MemoryFiles, DatabaseFiles
from orqestra.memory import PostgresMemory

DB_URL = "postgresql+asyncpg://..."

class ResearchReport(oq.BaseModel):
    answer: str
    sections: list[str]
    citations: list[oq.Citation]       # url, quote, retrieval date
    confidence: float
    open_questions: list[str]

web_researcher = oq.Agent(
    name="web_researcher",
    description="Searches and reads sources for one narrow question.",
    model="openai:gpt-5-mini",
    tools=[oq.toolkit.web_search, oq.toolkit.read_page],
    output_type=oq.Findings,
)

sandbox = oq.Sandbox.docker(image="orqestra/python:3.12", network=False, per="run")

research = oq.Agent(
    name="research_lead",
    model="anthropic:claude-sonnet-5-5",
    instructions=open("prompts/research_lead.md").read(),
    output_type=ResearchReport,

    # execution environment
    sandbox=sandbox,
    tools=[oq.toolkit.run_python, oq.toolkit.current_time],
    files=CompositeFiles({
        "/scratch/": MemoryFiles(),
        "/memory/":  DatabaseFiles(url=DB_URL, namespace="research-notes"),
        "/work/":    oq.files.SandboxFiles(sandbox),
    }),

    # context manager
    skills=oq.skills.from_dir("./skills"),
    memory=oq.MemoryConfig(store=PostgresMemory(url=DB_URL), read=True, write=True),
    context=oq.Context(
        max_tokens=150_000,
        offload=oq.Offload(over_tokens=4_000),
        clear=oq.ClearOldResults(after_turns=10),
        compaction=oq.compaction.Summarize(model="openai:gpt-5-mini", trigger=0.8),
        cache=oq.Cache(),
    ),

    # delegation
    planning=True,
    subagents=oq.Subagents([web_researcher], max_parallel=4, max_depth=1),

    # steering
    input_guardrails=[oq.guards.PromptInjection()],
    output_guardrails=[oq.guards.Grounded()],
    approvals=oq.Approvals(
        handler=my_handler,
        rules=[oq.approve_if(tool="write_file", when=lambda a: a["path"].startswith("/memory/"))],
    ),
    permission_mode="auto",
    budget=oq.Budget(max_cost_usd=3.00),
    limits=oq.Limits(max_steps=80, timeout="30m"),

    # durability
    checkpointer=oq.checkpointers.postgres(DB_URL),
    tracing=oq.tracing.langsmith(project="research"),
)

result = await research(
    "Which African banks have published AI governance policies, and what do they require?",
    run_id="research-001",
    user="user-42",
)

report: ResearchReport = result.parsed
print(report.answer)
print(f"${result.cost_usd:.2f}  steps={result.steps}  cache_hit={result.trace.cache_hit_rate:.0%}")
```

What happens during that call, in order:

1. The input guardrail scans the question. A memory lookup adds relevant facts about `user-42`.
2. The model calls `write_todos` and produces a plan.
3. It loads a skill (for example `citation-style`) when it needs it.
4. It calls `task` several times; `web_researcher` subagents read pages in their own windows and return `Findings` plus notes saved under `/work/`.
5. Large results are offloaded to files; old results are cleared; when the window passes 80%, the history is saved and summarized.
6. It writes the draft to `/work/report.md`, may run Python in the sandbox to check numbers, and returns a `ResearchReport`.
7. The output guardrail checks that each claim is supported by a cited source.
8. A checkpoint was written after every step above. At any point, `research.resume("research-001")` continues the run.

---

## 12. Testing without spending money

```python
from orqestra.testing import MockModel, script

model = MockModel(script=[
    script.tool_call("write_todos", todos=[{"text": "Find sources", "status": "pending"}]),
    script.tool_call("task", agent="web_researcher", instruction="Find sources"),
    script.text('{"answer": "...", "sections": [], "citations": [], "confidence": 0.5, "open_questions": []}'),
])

async def test_plan_then_delegate():
    agent = build_agent(model=model)
    result = await agent("Question")
    assert result.state.todos[0].text == "Find sources"
    assert result.trace.tool_names() == ["write_todos", "task"]

async def test_resume_after_kill(tmp_path):
    agent = build_agent(model=model, checkpointer=oq.checkpointers.sqlite(tmp_path / "r.db"))
    with oq.testing.kill_after_step(2):
        await agent("Question", run_id="r1")
    result = await agent.resume("r1")
    assert result.status == "completed"
    assert result.trace.tool_calls("refund") == 1      # a side effect ran once
```

Use `oq.testing.fake_clock` to jump three days for approval-expiry tests.

---

## 13. How this maps to LangGraph Deep Agents

| Deep Agents idea | Orqestra equivalent |
|---|---|
| `create_deep_agent(...)` | `oq.agents.deep(...)` (a preset of `oq.Agent`) |
| `write_todos` | `planning=True`, plan in checkpointed state |
| Virtual filesystem + backends | `FileBackend`: memory, local, database, sandbox, composite |
| `task` tool and subagents | `subagents=`, `as_tool()`, typed `handoffs=` |
| Summarization middleware | `context.compaction` (originals saved first, fail safe) |
| Large tool result eviction | `context.offload` (full result kept, preview shown) |
| Skills | `skills=` (progressive loading, versioned, traced) |
| Memory | `memory=` (facts, episodes, procedures; per-tenant; forget-user) |
| Human-in-the-loop interrupts | `approvals=` + checkpointer; waits days; edited arguments |
| LangGraph checkpointer | `checkpointer=` on the event journal |
| Prompt caching middleware | `context.cache` with per-provider mapping and cost split |

Build the same research agent in LangGraph Deep Agents first, note where its context grows and what breaks on resume, then use this document as the checklist for what Orqestra must do better: cost visibility per step, offload and compaction that never lose data, side effects that run once, approvals that wait days.

---

## 14. Parity additions (found by comparing with LangChain Deep Agents)

All are optional arguments. A plain `oq.Agent(...)` is unchanged without them.

### 14.1 File-based memory (`AGENTS.md`)

The simple form: a markdown file the agent reads at start and may update.

```python
agent = oq.agents.deep(
    model="openai:gpt-5",
    files=LocalFiles("./workspace"),
    memory_files=["/memory/AGENTS.md"],                 # loaded into the prompt, size-capped
    file_permissions=[oq.FilePermission(path="/memory/**", ops=["write", "edit"], mode="interrupt")],
)
```

Meaning: the agent starts every run knowing what is in `AGENTS.md` (team conventions, user preferences). It can propose changes with `edit_file`, but because of the rule above a person approves every change to `/memory/`. This sits beside the searchable memory store in section 6; use both if you want.

### 14.2 Path-based file permissions

```python
file_permissions=[
    oq.FilePermission(path="/secrets/**", ops=["read", "write"], mode="deny"),
    oq.FilePermission(path="/work/final/**", ops=["write", "edit"], mode="interrupt"),
    oq.FilePermission(path="/**", ops=["read"], mode="allow"),
]
```

Rules are checked in order; the first match wins; no match means allowed. Enforced inside the file tools (including the sandbox ones), so the model cannot argue its way around them. Subagents inherit the rules unless they set their own, which replace the parent's.

### 14.3 Background subagents

```python
indexer = oq.Agent(name="indexer", model="openai:gpt-5-mini", tools=[...])

lead = oq.agents.deep(
    model="anthropic:claude-sonnet-5-5",
    background_subagents=[oq.Background(indexer, max_live=3, inherit_budget=True)],
)
```

The model gets `launch_task`, `check_task`, `update_task`, `cancel_task`, `list_tasks`. It can start a long job, keep working, and collect the result later. The child is its own durable run, so it keeps going if the parent restarts. A remote child:

```python
oq.Background.remote("https://agents.acme.com/indexer", headers={"Authorization": "Bearer ..."})
```

### 14.4 Subagent inheritance and overrides

```python
reviewer = oq.SubAgent(
    name="reviewer",
    description="Reviews a draft for errors.",
    instructions="...",
    model="openai:gpt-5-mini",                    # override
    tools=[read_only_tools],                      # override
    approvals=oq.Approvals(rules=[...]),          # replaces the parent's for this subagent only
)
```

Default: a declarative subagent inherits approvals, file permissions, guardrails, budget, deadline, cancellation and tracing from the parent. Setting its own approvals, permissions or guardrails replaces the parent's for that subagent. Tenant and user always come from the run context. A `general-purpose` subagent exists by default; turn it off with `general_purpose_subagent=False`.

### 14.5 Response cache

```python
agent = oq.Agent(..., cache=oq.ResponseCache(backend="sqlite:///cache.db", ttl="7d", match="exact"))
```

Identical request, identical answer, zero cost, `cache_hit=True` on the span. Off by default. It is never used when a tool call with side effects is involved and is never shared across tenants. This is different from provider prompt caching in section 5.4.

### 14.6 Profiles per model family

```python
agent = oq.agents.deep(
    model="anthropic:claude-sonnet-5-5",
    profiles=[
        oq.Profile(match="anthropic:*", prompt_suffix="Prefer fewer, larger tool calls."),
        oq.Profile(match="openai:gpt-5-mini", exclude_tools=["python_repl"],
                   context=oq.Context(offload=oq.Offload(over_tokens=2_000))),
    ],
)
```

The matching profile is applied automatically and listed in the trace. Arguments you pass yourself always win over a profile.

### 14.7 Prompt preview, stack control, custom state, debug

```python
print(agent.prompt_preview())                       # exactly what the model will receive (no secrets)

agent = oq.Agent(..., exclude=["compaction"])        # turn a built-in step off by name
agent = oq.Agent(..., hooks=[oq.hook.after("compaction", my_hook)])

class MyState(oq.RunState):
    page_url: str = ""
    file_urls: list[str] = []

agent = oq.Agent(..., state=MyState)                # extra fields are checkpointed and in result.state

agent = oq.Agent(..., debug=True)                   # prints steps, offloads and compactions; never secrets
```

Protected steps (the file and subagent tools when on, and the guard that keeps every tool call paired with its result) cannot be excluded; trying raises a clear error.

### 14.8 Layered skills

```python
skills=[
    oq.skills.from_package("org_skills"),      # company-wide
    oq.skills.from_dir("./team"),              # team
    oq.skills.from_dir("./project"),           # project; same-name skills here win
]
```

---

## 15. Study plan for the three frameworks you are learning

The goal of learning each framework is to find what to add or avoid. For each one, build the same two agents (research, support triage), then write a short note and add lines to the idea ledger (`docs/framework-ideas.md`).

| Framework | Look for | Orqestra section it feeds |
|---|---|---|
| OpenAI Agents SDK | handoffs, agents as tools, guardrails, sessions, tracing, run context, approvals | 7, 9, 10 |
| LangChain / LangGraph / Deep Agents | state and checkpointer, interrupts, store, subagents, file backends, summarization, offloading, permissions | 2, 5, 7, 9, 10, 14 |
| CrewAI | roles and tasks, crews and flows, memory, delegation, sequential and hierarchical process | 6, 7 |

Questions to answer for every framework: where did context grow, what happened when I killed the process mid-run, how easy was it to see cost per step, what could I not change without fighting the framework.

---

## 16. Calling agents: `invoke`, `ainvoke`, `stream`, `batch`

Both `oq.Agent` and `oq.agents.deep` are called the same way. Full rules are in `TOOLKIT_USAGE.md` section 24.2.

```python
r = agent.invoke("Research ...", run_id="run-7", session="user-42")        # sync
r = await agent.ainvoke("Research ...", run_id="run-7")                     # async (same as await agent("..."))

for ev in agent.stream("Research ...", mode="events"):                      # sync iterator
    if ev.type == "todos.updated":
        print([t.text for t in ev.todos])

async for ev in agent.astream("Research ...", mode="events"):               # async iterator
    ...

results = agent.batch(["Question 1", "Question 2"], max_concurrency=2)      # one run each, in order
```

For long runs, give a `run_id` so you can recover the run later with `await agent.resume("run-7")` (async only). Inside a web server use the async names; the sync names raise a clear error when called from a running event loop.

---

## 17. Sharing skills and agents with other people

Skills are folders, so they can be shared like any open-source package. Details: roadmap "Skills ecosystem" and `TOOLKIT_USAGE.md` section 24.3.

**Write one**

```bash
orq skills new code-review
orq skills validate ./my-pack      # format, description quality, scanner
orq skills test ./my-pack          # does the model load it when relevant, and follow it?
```

**Publish one:** put the folder in a git repository with an `orqestra-skills.toml`, or publish to the Orqestra registry (`orq skills publish`) once the cloud exists. The SDK works fully with folders and git alone.

**Use someone else's**

```bash
orq skills install https://github.com/acme/dev-skills --version 1.2.0
```

```python
agent = oq.agents.deep(llm, skills=[oq.skills.from_package("dev_skills")], sandbox=oq.Sandbox.docker(network=False))
r = agent.invoke("Review this pull request and list security problems.")
print(r.trace.skills_loaded)    # [("security-review", "1.2.0", "<hash>")]
```

**Why this is safe to do:** an installed skill starts untrusted. It can add instructions, nothing more: no new tools, no change to approvals or guardrails, no scripts outside a sandbox. Install shows what the skill asks for and enables nothing by default. The lock file pins version and content hash, so an update never changes behaviour silently.

**A software-delivery agent** (planning, testing, debugging, security, performance, review, shipping) is then: the deep agent, a sandbox for running tests, a pack with one skill per stage, git tools, and an approval rule on `git push`. Shipping always waits for a person.
