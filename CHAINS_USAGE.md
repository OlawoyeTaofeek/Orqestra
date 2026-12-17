# Chains, templates, structured output and RAG

How a prompt template, a model, an output format, retrieval and an agent fit together in Orqestra.

**Status: design target, except where marked "built today".** Built today: `LLM`, `achat`, `response_format=` with `response.parsed`, `oq.system` / `oq.user`, `@oq.tool`, `Budget`. Not built: `Invokable`, `>>` chains, `oq.template`, `oq.parse`, `oq.fn`, `oq.parallel`, `oq.Agent`, `oq.Flow`, `oq.knowledge`. Names marked `(?)` are not final. Roadmap entries: Stage 4.2 (chains, `Invokable`), Stage 5.3 (versioned prompts), Stage 6.4 (retrievers).

---

## 1. The one idea

Every piece has the same four calls: `invoke`, `ainvoke`, `stream`, `astream` (plus `abatch`). Any piece can be joined to the next with `>>`.

| Piece | Takes | Gives |
|---|---|---|
| `oq.template(...)` | a dict of variables | messages |
| `LLM` | messages (or a string) | `ChatResponse` |
| `oq.parse(Type)` | a `ChatResponse` | a validated `Type` |
| `retriever` | a question | `list[Hit]` |
| `tool` | its arguments | its result |
| `oq.Agent` | a question or messages | `AgentResult` |
| `oq.Flow`, `Chain` | their input | their output |

A chain is a `Flow` underneath (roadmap Stage 4.2). So it is traced, budgeted, retried and streamed like any flow, and it can be promoted to a named flow later.

---

## 2. Prompt templates, then the model

### Built today (plain Python, works now)

```python
import orqestra as oq
from pydantic import BaseModel

class Summary(BaseModel):
    title: str
    points: list[str]

llm = oq.LLM("openai:gpt-4o")

r = await llm.achat(
    [oq.system("You summarise documents for busy managers."),
     oq.user(f"Summarise:\n{text}")],
    response_format=Summary,          # strict structured output, validated
)
summary: Summary = r.parsed           # StructuredOutputError if the answer did not fit
```

### As a chain (design)

```python
summarise = (
    oq.template(                                          # (?)
        system="You summarise documents for busy managers.",
        user="Summarise:\n{text}",
    )
    >> llm
    >> oq.parse(Summary)                                  # (?)
)

summary = await summarise.ainvoke({"text": doc})          # -> Summary
```

Rules for templates:

- **Variables are checked when the chain is built**, not when it runs. `{txt}` instead of `{text}` fails at build time with the list of known variables.
- **Plain substitution only.** `{name}` is replaced by the value. There is no code, no expressions, no `eval`. A literal brace is written `{{`.
- **A value is never trusted as instructions.** Text from users, documents or the web goes into the `user` message (or a clearly marked block), not into `system`.
- **The result is messages**, so roles, images and documents work: `oq.template(user=[oq.text("What is in this?"), oq.image("{photo}")])` `(?)`.
- **A versioned prompt is the same thing.** `oq.prompt("support-reply", label="production")` (Stage 5.3) is fetched by name and label, and also works as a template step. Change the prompt in the cloud, not in the code.

```python
chain = oq.prompt("support-reply", label="production") >> llm >> oq.text     # (?) oq.text returns the answer string
```

---

## 3. Output formatting

Three ways, from strict to loose.

```python
# 1. A typed object (uses the provider's strict structured output; built today in llm.achat)
>> llm.bind(response_format=Summary) >> oq.parse(Summary)

# 2. Just the text
>> llm >> oq.text

# 3. A pattern (built today: response_format with a regex; the match becomes the output)
>> llm.bind(response_format=oq.ResponseFormat.regex(r"\d{4}-\d{2}-\d{2}"))      # (?) spelling
```

`oq.parse(Summary)` uses the model's parsed result when there is one, and otherwise parses the text with the same code that `achat` uses (`parse_structured`: strips code fences, removes the nulls that strict mode adds, validates).

When the answer does not fit the type:

```python
>> oq.parse(Summary, on_error="retry", max_retries=2)       # (?) send the error back to the model once or twice
>> oq.parse(Summary, on_error="raise")                      # default: StructuredOutputError, with the raw text kept
```

Every retry is a separate model call in the trace, with its cost.

---

## 4. Streaming through a chain

```python
async for piece in summarise.astream({"text": doc}):
    print(piece, end="")           # text arrives as the model writes it
```

A typed final step (`oq.parse`) can only produce its object at the end, so the chain streams text up to that step, then yields the finished object last. `mode="events"` gives step start and end events as well.

---

## 5. RAG in a chain

A retriever is a step like any other. It takes a question and gives typed hits.

```python
kb = oq.knowledge.create("docs", store=oq.stores.qdrant(), embedder=oq.embed("openai:text-embedding-3-small"))
retriever = kb.retriever(search="hybrid", top_k=10, final_k=4)

def show_hits(hits: list[oq.Hit]) -> str:
    return "\n\n".join(f"[{h.citation_id}] {h.text}" for h in hits)

class Answer(BaseModel):
    text: str
    sources: list[str]            # citation ids the answer used

rag = (
    oq.parallel(                                           # (?) run side by side, merge into a dict
        context=retriever >> oq.fn(show_hits),             # (?) wrap a plain function
        question=oq.passthrough,                           # (?) the original question, unchanged
    )
    >> oq.template(
        system="Answer only from the context. Cite ids like [3]. Say 'unsure' if the context does not cover it.",
        user="Context:\n{context}\n\nQuestion: {question}",
    )
    >> llm.bind(response_format=Answer)
    >> oq.parse(Answer)
)

answer = await rag.ainvoke("Are there multilingual models in Transformers?")   # -> Answer
```

Rules from Stage 6.4 that apply here:

- Retrieved text is **untrusted data**. It is put in the `Context` block, and an instruction inside a document cannot become a command.
- Tenant and permission filters come from the run context, never from the model or the template.
- Embedding, search and model calls all count toward one `Budget`.
- Each retrieval is one span, with scores before and after reranking and the chunks returned.

A fixed chain like this is **RAG every time**. When the model should decide whether and what to search, use the agent (section 6). If you want a whole ready pipeline (rewrite, hybrid search, rerank, answer, claim check) as one step, use `oq.rag.pipeline(kb, ...)`: it is also an `Invokable` and returns a `RagAnswer`.

---

## 6. Agents, tools and flows are steps too

```python
agent = oq.Agent(name="docs-agent", model=llm, tools=[
    kb.retriever().as_tool("search_docs", "Search the documentation."),
    oq.toolkit.web_search(backend="brave"),
])

# An agent in a chain: the model chooses the tools, the chain formats the result.
report = oq.template(user="Question: {q}") >> agent >> oq.fn(lambda r: r.text.upper())    # (?) fn shape

# A tool in a chain: no model, just a call.
>> lookup_order >> oq.template(user="Explain this order: {order}") >> llm

# A chain as a tool for an agent (ToolSource, Stage 4.2):
agent = oq.Agent(..., tools=[summarise.as_tool("summarise", "Summarise a document.")])
```

Which to use:

| You want | Use |
|---|---|
| Fixed steps, always the same order | a chain (`>>`) |
| The model chooses tools and when to stop | `oq.Agent` |
| Branches, loops, a human approval, a restart after a crash | `oq.Flow` (a chain turns into one with `chain.to_flow()`) |
| Both: fixed process, model-chosen tools in one step | an agent as one step in a chain or flow |

---

## 7. Types, tracing, cost

```python
summarise: oq.Invokable[dict[str, str], Summary]       # (?) what pyright infers for the chain above
```

- Each step declares what it takes and gives. If the left side cannot feed the right side (a `str` into a step that needs a dict), **pyright flags the `>>`** before you run anything.
- A chain run is **one trace** with one span per step: template, model call (attempts, tokens, cost, routing), parse (and its retries), retriever, tool, agent. The trace UI shows the same Definition and Execution graph as for a flow.
- `chain.graph().to_mermaid()` draws it without running it.
- One `Budget` and one deadline cover the whole chain: `await rag.ainvoke(q, budget=oq.Budget(max_cost_usd=0.05))`.
- Retries, fallback to another model and routing come from the `LLM`, not from the chain, so they behave the same everywhere.

---

## 8. Promote a chain to a flow

When a chain needs a branch, a loop or a human step, it does not get rewritten.

```python
flow = rag.to_flow("rag")                                # (?) the same steps as flow nodes
grade = flow.add(oq.nodes.llm(model="openai:gpt-4o-mini", output=Grade, prompt="..."))
flow.last >> grade                                       # (?)
grade.case(lambda s: not s.grade.grounded, goto=flow.first, max_iterations=2)
```

See `examples/agentic_rag_flow.py` for a full flow, and `examples/agentic_rag.py` for the agent-only version of the same RAG task.

---

## 9. What is decided and what is open

| Item | Status |
|---|---|
| `llm.achat`, `response_format=`, `response.parsed`, `oq.system`, `oq.user` | **Built** |
| `Invokable` protocol, `>>`, `Chain` as a flow | Designed (Stage 4.2) |
| Versioned prompts `oq.prompt(name, label=)` | Designed (Stage 5.3) |
| `kb.retriever()`, `.as_tool()`, `oq.rag.pipeline` | Designed (Stage 6.4) |
| `oq.template`, `oq.parse`, `oq.text`, `oq.fn`, `oq.parallel`, `oq.passthrough` | Names open `(?)` |
| `llm.bind(...)`, `llm.with_options(...)`, `on_error="retry"` on `oq.parse` | Names open `(?)`; both `bind` and `with_options` decided |
| `oq.Hit`, `Hit.citation_id` | Designed (Stage 6.4) |

Decisions (2026-10-27):

1. **`oq.parse` accepts both** a `ChatResponse` and any plain text. With a response it uses the model's parsed result when there is one; with text it parses the text.
2. **Both `bind` and `with_options`**, for different jobs (see below).
3. **A chain's input may be a dict or, for a single-variable template, a string.** The dict form is the normal one and the one the docs use; a string is a shortcut.
4. **Two entry points:** `oq.template(...)` for inline text and `oq.prompt(name, label=...)` for versioned prompts.

### `bind` and `with_options`

| | `llm.bind(...)` | `llm.with_options(...)` |
|---|---|---|
| What it changes | The **call**: the request fields sent with every use of this step | The **client**: how the LLM itself behaves |
| Examples | `response_format=Summary`, `temperature=0`, `max_tokens=300`, `tools=[...]`, `reasoning=...` | `retry=oq.Retry(...)`, `fallback=...`, `routing=...`, `timeout=`, a different model list |
| Same names as | The options of `llm.achat(...)` | The arguments of `oq.LLM(...)` |
| Returns | An `Invokable` step that still behaves like the LLM | A new `LLM` (the old one is untouched) |
| Use it when | One step needs a different output type or setting than another step using the same LLM | A whole group of steps needs different resilience, routing or limits |

```python
llm = oq.LLM("openai:gpt-4o")                                   # one client

summarise = oq.template(user="Summarise: {text}") >> llm.bind(response_format=Summary, temperature=0)
extract   = oq.template(user="List dates in: {text}") >> llm.bind(response_format=Dates)

careful = llm.with_options(retry=oq.Retry(max_attempts=5), fallback=oq.Fallback(["anthropic:claude-sonnet-5-5"]))
risky   = oq.template(user="...") >> careful.bind(response_format=Verdict)
```

Rule of thumb: **`bind` is about what you ask, `with_options` is about how the client behaves.** Both return new objects and never change the original, so one LLM can be shared safely. (`Retry` and `Fallback` argument names above are illustrative; check the built classes when this is implemented.)

