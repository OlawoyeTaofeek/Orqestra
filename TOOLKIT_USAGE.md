# Orqestra Toolkit: how it will be used

**Status: design target. None of `oq.toolkit`, `oq.hosted`, `oq.Agent` or `oq.Sandbox` exists yet.**
This file shows the code as it should work when Stage 2.5 and Stage 3 are done. Names marked with (?) are guesses to confirm before building.
What does exist today: `oq.LLM`, `@oq.tool`, `oq.ToolExecutor`, `oq.RunContext`, `oq.Budget`, `oq.BudgetExceededError`.
`ROADMAP.md` is not changed by this file.

Every toolkit tool follows the same rules as a tool you write yourself: typed arguments and results, a timeout, a result size cap,
correct `side_effects` and `needs_approval`, cost recorded, fetched content marked untrusted.

---

## 1. Quick start

```python
import asyncio
import orqestra as oq

llm = oq.LLM("gemini-3.1-flash-lite")

agent = oq.Agent(
    llm,
    system="Answer with sources. Say when you are unsure.",
    tools=[
        oq.toolkit.web_search,      # defaults: DuckDuckGo, no key needed
        oq.toolkit.read_page,
    ],
)


async def main() -> None:
    r = await agent("What changed in Nigeria's cashless policy this year?")
    print(r.text)
    print(r.citations)     # (?) the pages it actually read
    print(r.cost_usd)
    await llm.aclose()


asyncio.run(main())
```

---

## 2. Generic tools (same interface on every backend)

Use a tool bare for defaults, or call it to configure.

```python
oq.toolkit.web_search                                     # DuckDuckGo
oq.toolkit.web_search(backend="tavily", max_results=5)    # key from TAVILY_API_KEY
oq.toolkit.web_search(backend="exa")
oq.toolkit.web_search(backend="brave")                    # swap backends, nothing else changes

oq.toolkit.read_page                                      # plain fetch, cleaned to Markdown
oq.toolkit.read_page(max_chars=20_000, allow_pdf=True)
oq.toolkit.read_page(backend="firecrawl")                 # Firecrawl as the fetch engine (JavaScript-heavy pages)
```

Search results are typed:

```python
# SearchHit: title, url, snippet, published (date or None), source (backend name)
```

---

## 3. Keys: three ways, all supported

Order of precedence: argument, then `llm.yml`, then environment variable.

```python
# 1. argument (quick tests; never commit a real key)
oq.toolkit.web_search(backend="tavily", api_key=os.getenv("TAVILY_API_KEY"))
oq.toolkit.web_search(backend="tavily", api_key="tvly-...")
```

```yaml
# 2. llm.yml
toolkit:
  web_search:
    backend: tavily
    api_key: ${TAVILY_API_KEY}
```

```python
# 3. environment (TAVILY_API_KEY, EXA_API_KEY, FIRECRAWL_API_KEY, BRAVE_API_KEY, ...)
oq.toolkit.web_search(backend="tavily")
```

Rules:

- A missing key fails when the agent is built: `TAVILY_API_KEY is not set (backend="tavily")`.
- Keys are secrets: never printed, logged, traced, or shown to the model.
- Per-user keys (each customer has their own): the key comes from a secrets resolver on the run context.

```python
ctx = oq.RunContext(secrets=lambda name: vault.get(user_id, name))     # (?) exact shape
r = await agent("...", context=ctx)
```

---

## 4. Service bundles (everything one provider offers)

Generic tools cover the common ground. A bundle exposes the whole service. Tool names get the provider prefix, so two bundles never clash.

```python
tavily = oq.toolkit.tavily()        # tavily_search, tavily_extract, tavily_crawl, tavily_map
exa = oq.toolkit.exa()              # exa_search, exa_contents, exa_find_similar, exa_answer
firecrawl = oq.toolkit.firecrawl()  # firecrawl_scrape, firecrawl_crawl, firecrawl_map, firecrawl_search, firecrawl_extract
```

(The capabilities above match each service's public API as I understand it; they are checked against current docs when built.)

Choosing what the model gets:

```python
oq.toolkit.tavily(only=["search", "extract"])              # no crawl
oq.toolkit.firecrawl(approve=["crawl"])                    # a person approves each crawl
oq.toolkit.exa(prefix=False)                               # plain names: search, contents, ...
oq.toolkit.tavily(api_key=os.getenv("TAVILY_API_KEY"))
```

```yaml
toolkit:
  tavily:
    api_key: ${TAVILY_API_KEY}
    only: [search, extract]
  exa:
    api_key: ${EXA_API_KEY}
  firecrawl:
    api_key: ${FIRECRAWL_API_KEY}
    only: [scrape, map]
    approve: [crawl]
```

```python
agent = oq.Agent(llm, tools=[oq.toolkit.tavily(), oq.toolkit.exa(), oq.toolkit.firecrawl()])   # picks up the YAML
```

Rules for every bundle:

- One key and one HTTP client per bundle.
- Credit-heavy calls (crawl, deep research) report their cost, so they count toward the run's `Budget`.
- Fetched content is marked untrusted.
- A name clash fails when the agent is built, naming both tools.

---

## 5. Provider-hosted tools

Declared in the tool list; each adapter translates to the provider's own tool (OpenAI Responses, Anthropic server tools, Gemini Google Search grounding).

```python
agent = oq.Agent(
    llm,
    tools=[oq.hosted.web_search(fallback=oq.toolkit.web_search)],
)
```

- Provider has a hosted search: used. Provider has none (for example a local Ollama model): the fallback tool runs, or a clear error if there is no fallback.
- Sources the provider returns become `Citation` blocks; the per-search charge is recorded in `usage`.
- Same pattern for `oq.hosted.code_execution()` and `oq.hosted.file_search()`.

---

## 6. Your own tools and everyday tools, mixed

```python
agent = oq.Agent(
    llm,
    tools=[
        lookup_order,                                   # your @oq.tool functions
        create_ticket,
        oq.toolkit.current_time(timezone="Africa/Lagos"),
        oq.toolkit.calculator,                          # safe, no eval
        oq.toolkit.http_request(allow=["api.paystack.co"]),   # (?) allow-list; non-GET needs approval
        oq.toolkit.read_file(folder="./data"),
        oq.toolkit.write_file(folder="./out"),          # side_effects=True
        oq.toolkit.json_query,
        oq.toolkit.csv_query,
    ],
)
```

---

## 7. Human in the loop, and a typed final result

```python
class Plan(oq.BaseModel):                 # (?) or pydantic.BaseModel
    steps: list[str]
    estimated_cost_ngn: int


agent = oq.Agent(
    llm,
    tools=[oq.toolkit.ask_user, oq.toolkit.finish(output_type=Plan)],
)

r = await agent("Plan my shop's restock for next week")
# The run pauses at ask_user until a person answers (its state is saved, the process can exit),
# then ends with a validated Plan.
plan: Plan = r.output                     # (?) name
```

Approval for a risky tool:

```python
oq.toolkit.firecrawl(approve=["crawl"])
# the approval request shows the real arguments, e.g. crawl(url="https://example.com", limit=200), not "[object Object]"
```

---

## 8. Running code, only in a sandbox

```python
sandbox = oq.Sandbox.docker(memory="512m", network=False)
agent = oq.Agent(llm, tools=[oq.toolkit.run_python(sandbox=sandbox)])
```

With no `sandbox=`, `run_python` refuses to run. It never executes on your machine.

---

## 9. Audio

```python
text = await oq.toolkit.transcribe.invoke({"audio": "meeting.mp3"})

agent = oq.Agent(llm, tools=[oq.toolkit.transcribe, oq.toolkit.finish(output_type=Plan)])
await agent("Turn the meeting in meeting.mp3 into an action plan")
```

---

## 10. Planning and files (deep-agent tools)

```python
agent = oq.agents.deep(                   # (?) preset from Stage 3
    llm,
    tools=[oq.toolkit.tavily(), oq.toolkit.read_page],
)
# Includes write_todos (a plan the agent updates) and a virtual filesystem (write_file / read_file / ls in run state),
# so long research does not overflow the context window.
```

---

## 11. Safe set

```python
tools = oq.toolkit.all_safe()
```

Everything with no side effects and no approval needed. (?) Includes `read_page`: it fetches from the web but changes nothing, and its content is marked untrusted.

---

## 12. Without `Agent` (works today's way)

Toolkit tools are ordinary `@oq.tool` functions.

```python
executor = oq.ToolExecutor([oq.toolkit.web_search, oq.toolkit.read_page])
ctx = oq.RunContext(budget=oq.Budget(max_cost_usd=0.05, max_llm_calls=8))

messages: list[oq.Message] = [oq.user("Find the CBN's latest circular on POS charges")]

while True:
    r = await llm.achat(messages, tools=executor.specs(), context=ctx)
    messages.append(r.message)
    if not r.has_tool_calls:
        print(r.text)
        break
    for e in await executor.execute_many(r.tool_calls, ctx):
        print(f"{e.call.name}({e.call.arguments}) -> {e.result.content[:200]}")
        messages.append(e.message)
```

---

## 13. Reading the result

```python
r = await agent("...")

r.text           # final answer
r.output         # (?) validated object when finish(output_type=...) was used
r.citations      # (?) pages and sources actually used
r.cost_usd       # models + billed tool calls
r.usage          # tokens, per call
r.routing        # which model answered and why
r.steps          # (?) every tool call: name, arguments, result, duration, cost, attempts
```

---

## 14. Limits and errors

```python
agent = oq.Agent(llm, tools=[...], max_rounds=8, max_cost_usd=0.10)

try:
    r = await agent("...")
except oq.BudgetExceededError as e:
    print("Stopped by budget:", e)
```

At build time (before any model call): missing key, name clash between two tools, `run_python` without a sandbox when one is required.
During a run: a failing tool becomes an error result the model can read, not a crash; a side-effecting tool that times out is never retried automatically.

---

## 15. A realistic setup: Lagos shop assistant

```yaml
# llm.yml
toolkit:
  tavily:
    api_key: ${TAVILY_API_KEY}
    only: [search, extract]
  firecrawl:
    api_key: ${FIRECRAWL_API_KEY}
    only: [scrape]
```

```python
class Answer(oq.BaseModel):
    reply: str
    sources: list[str]
    needs_human: bool


agent = oq.Agent(
    oq.LLM(models=["gemini-3.1-flash-lite", "gpt-4o-mini"],
           routing=oq.Routing(strategy="cost"),
           fallback=oq.Fallback(order="priority", cooldown=60)),
    system=SUPPORT_SYSTEM,
    tools=[
        lookup_order, check_refund_policy, create_ticket,      # your tools
        oq.toolkit.current_time(timezone="Africa/Lagos"),
        oq.toolkit.tavily(),                                   # reads the YAML
        oq.toolkit.firecrawl(),
        oq.toolkit.ask_user,
        oq.toolkit.finish(output_type=Answer),
    ],
    max_rounds=8,
    max_cost_usd=0.05,
)
```

---

## 16. Testing an agent that uses the toolkit (proposed)

```python
fake = oq.toolkit.testing.search([                     # (?) a fake backend for tests, no network, no key
    oq.SearchHit(title="CBN circular", url="https://cbn.gov.ng/x", snippet="..."),
])
agent = oq.Agent(mock_llm, tools=[oq.toolkit.web_search(backend=fake)])
```

---

## Open questions (confirm before building)

1. Names: `r.citations`, `r.output`, `r.steps`, `oq.BaseModel` (or plain pydantic).
2. `all_safe()` includes `read_page`?
3. Secrets resolver shape on `RunContext`.
4. `http_request` allow-list: required, or optional with a warning?
5. Bundle tool names: provider prefix by default (decided), `prefix=False` to turn it off.
