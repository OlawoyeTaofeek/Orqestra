# Chains and prompt templates

A chain joins steps with `>>`. Each step takes a value and returns one, and the next step receives it:

```python
from orqestra.chains import parse, template

define = template(system="Answer in one sentence.", user="Define {term}.") >> llm >> parse()
define.invoke({"term": "gradient underflow"})   # a string
```

Everything here is in `orqestra.chains` (also reachable as `oq.chains`). The runnable tour, including a RAG over a
PDF with three models, is [`examples/notebooks/chains_tutorial.ipynb`](../../examples/notebooks/chains_tutorial.ipynb);
the same RAG in LangChain, compared, is [`chains_vs_langchain.ipynb`](../../examples/notebooks/chains_vs_langchain.ipynb).

## What exists, and what does not

| Exists | Not yet |
|---|---|
| `template`, `placeholder`, `>>`, `parse`, `fn`, `parallel`, `passthrough`, `step` | branches on a condition, loops, a human step |
| `invoke` / `ainvoke`, `batch` / `abatch`, `stream` / `astream` | resuming a chain after a crash |
| a `chain.step` event per step and a `chain.completed` event; budgets and cancellation from the run context | a chain as a `Flow` (`chain.to_flow()`) |
| native structured output when `parse(Model)` follows a model | type checking that one step's output fits the next step's input |

Those missing pieces belong to flows (ROADMAP Stage 4.2), which will build on the same steps.

## Templates

```python
from orqestra.chains import placeholder, template

prompt = template("Summarise:\n{text}")                                  # one user message
prompt = template(system="You explain to {audience}.", user="What is {topic}?")
prompt = template(system="Be brief.", messages=[placeholder("history", optional=True), ("user", "{question}")])

prompt.variables                   # ('audience', 'topic'): the values it still needs
prompt.format(audience="students", topic="FP16")   # a list of messages
prompt.text(audience="students", topic="FP16")     # the same, as one string (for checking)
prompt.partial(audience="adults")                  # a new template with that value fixed
prompt.named("explain")                            # the name shown in traces and errors
```

Rules:

- A placeholder is `{name}`, where `name` is a Python identifier. Write `{{` and `}}` for literal braces (a JSON
  example inside the prompt). Anything else between braces (`{"a": 1}`, `{0}`, `{a.b}`, an unclosed `{`) raises
  `TemplateError` **when the template is created**, with that advice.
- A missing value raises `TemplateError` listing what is missing and what was given (`error.missing`). Extra values
  are ignored, so one dictionary can feed several templates.
- Values are converted with `str()` and inserted exactly as they are. A value that contains braces is not filled
  again, so text from a user or a document cannot inject another placeholder.
- `placeholder(name)` takes a message or a list of messages (chat history); text there is refused. An optional
  placeholder may be left out and is not listed in `variables`.
- Roles in `messages=[...]` are `system`, `user` (or `human`) and `assistant` (or `ai`), or pass message objects.

## Steps

`>>` turns its operands into steps. `step(x, **options)` does it explicitly, with options.

| Value | Step | Takes | Returns |
|---|---|---|---|
| a `Template` | fills it | a dict, or one value if it needs exactly one | a list of messages |
| an `LLM` | a model call (`step(llm, temperature=0, max_tokens=300)`) | messages, a string or a `ChatRequest` | a `ChatResponse` |
| a knowledge base or retriever (anything with `asearch`) | a search (`step(kb, k=4, mode="hybrid")`) | the question (a string) | a list of `Hit` |
| anything with `ainvoke` (an `Agent`) | its `ainvoke` | its input | its result |
| a function, sync or async | `fn(function)` | the previous output | its return value |
| a dict of steps | `parallel(**dict)` | one value, given to every branch | a dict of outputs |

- `parse()` gives the answer's text; `parse(dict)`, `parse(list[str])` or any type Pydantic validates reads the JSON in
  the answer (a fenced block, or from the first `{` or `[`). `parse(SomePydanticModel)` directly after a model step
  makes the chain send that model as `response_format`, so the provider returns validated structured output;
  `native=False` turns this off. Invalid JSON raises `StructuredOutputError` with the answer in `error.text`.
- `parallel(a=..., b=...)` runs its branches at the same time. `passthrough()` returns its input, to carry the
  question beside a search.
- A model step refuses a dict (before any call, so nothing is paid): put a template in front of it.
- A search step refuses anything but a string, with advice to use `passthrough()`.
- Unnamed chains flatten (`(a >> b) >> c` has three steps). `chain.named("x")` keeps a chain as one named step, shown
  in `repr`, traces and errors.

## Running

```python
chain.invoke(value)                     # sync; works in scripts, web handlers and notebooks
await chain.ainvoke(value)

chain.batch(values, max_concurrency=5)                       # outputs in input order
chain.batch(values, return_exceptions=True)                  # a failure in its place; the others go on

stream = chain.stream(value)            # the text of the chain's last model step, as it is written
for text in stream:
    print(text, end="")
stream.output                           # what invoke would have returned
async for text in chain.astream(value): ...
```

Streaming: steps before the last model step run first; its text is streamed; steps after it run on the finished
response. A chain with no model step streams nothing and still has `.output`. Leaving the loop early (or `aclose()`)
cancels the run, and with it the model call. Without `return_exceptions`, the first failure in a batch is raised and
the inputs still running are cancelled.

## Production behaviour

```python
ctx = oq.RunContext(budget=oq.Budget(max_cost_usd=0.05), bus=bus)
chain.invoke(value, context=ctx)
```

- **Run context.** A chain runs in the active run context, or the one passed as `context=`. Every model call and
  embedding inside it counts against that context's budget, so a chain with three model calls cannot spend three
  times the limit; a call that would exceed it raises `BudgetExceededError` before it is sent.
- **Events.** Each step emits `ChainStepCompleted` (`chain.step`: chain, step, index, ok, error, duration) and the
  chain emits `ChainCompleted` (`chain.completed`: steps, ok, streamed, duration), beside the model's own `llm.*`
  events.
- **Errors keep their type.** A `ProviderError` from step 3 is still a `ProviderError`, with a note
  (`error.__notes__`) such as `In chain 'rag', step 3 of 4 (model).` Only the innermost chain adds a note.

## RAG with a knowledge base

```python
from orqestra.chains import fn, parallel, parse, passthrough, step, template
from orqestra.knowledge import KnowledgeBase, format_hits, load, split

paper = KnowledgeBase("paper", embedder="openai:text-embedding-3-small", split=split.recursive(size=1000, overlap=150))
paper.add(load("paper.pdf"))

prompt = template(
    system="Answer only from the numbered context and cite passages like [1]. "
           "If the context does not contain the answer, say \"The paper does not say.\"",
    user="Context:\n{context}\n\nQuestion: {question}",
)
rag = parallel(context=paper.retriever(k=4, mode="hybrid") >> fn(format_hits), question=passthrough()) >> prompt >> llm >> parse()
rag.invoke("Why is loss scaling needed?")
```

`format_hits(hits, max_chars=None)` numbers the passages and labels each with its title (or file name), section and
page. To return the sources with the answer, keep the hits beside the question and produce both:

```python
def to_prompt(found):
    return {"context": format_hits(found["hits"]), "question": found["question"]}

with_sources = (
    parallel(hits=paper.retriever(k=4), question=passthrough())
    >> parallel(answer=fn(to_prompt) >> prompt >> llm >> parse(), pages=fn(lambda f: sorted({h.chunk.page for h in f["hits"]})))
)
```

For a small local model (Llama 3.2 1B in Ollama), fewer passages (`k=2`) and one plain instruction usually give
better answers than four passages and several rules; the notebook shows the difference.

## Model settings

Some models do not honour every setting. Google has deprecated `temperature`, `top_p` and `top_k` for Gemini 3.5
Flash-Lite and newer, and ignores in-range values without a warning; Orqestra refuses them for those models with
`UnsupportedParameterError` instead, so `step(gemini, temperature=0)` fails before the call rather than being quietly
ignored. Leave sampling settings off for those models.
