# Orqestra

**One Python SDK for many AI models, with tools, agents, approvals, budgets, retries, fallback and tracing built in.**

Built for Africa, usable worldwide. Orqestra is made for applications where an AI talks to real customers and touches
real money, on networks that are not always reliable: a payment happens once, a spending limit holds, a failed model
hands over to the next one, and every cost you see is either exact or clearly marked as unknown.

```python
import orqestra as oq

llm = oq.LLM("openai:gpt-4o-mini")
answer = llm.chat("Say good morning in Yoruba.")

print(answer.text)        # for example: E kaaro
print(answer.cost_usd)    # what this call cost, worked out for you
```

Change `"openai:gpt-4o-mini"` to `"gemini:gemini-3.5-flash-lite"`, `"anthropic:claude-sonnet-5-5"` or
`"ollama:llama3.2"`, and nothing else in your code changes.

---

## Contents

1. [What Orqestra is](#what-orqestra-is)
2. [What is built, and what is planned](#what-is-built-and-what-is-planned)
3. [Install](#install)
4. [The guide, from first call to production](#the-guide-from-first-call-to-production)
   - [1. Your first call](#1-your-first-call) · [2. Providers](#2-providers-change-one-string) ·
     [3. Messages and images](#3-messages-system-prompts-and-images) · [4. Streaming](#4-streaming) ·
     [5. Typed output](#5-typed-output) · [6. Errors](#6-when-something-goes-wrong)
   - [7. Several models](#7-several-models-routing-retry-and-fallback) · [8. Settings file](#8-a-settings-file-llmyml) ·
     [9. Costs](#9-costs-you-can-trust) · [10. Budgets](#10-spending-limits-that-hold)
   - [11. Tools](#11-tools-let-the-model-use-your-functions) · [12. Approvals](#12-a-person-approves-before-anything-risky) ·
     [13. Money safety](#13-money-safety-an-action-happens-once) · [14. Ready-made tools](#14-ready-made-tools-hosted-tools-and-a-code-sandbox)
   - [15. Agents](#15-agents) · [16. Teams of agents](#16-teams-of-agents) · [17. MCP](#17-mcp-servers) ·
     [18. Guardrails and hooks](#18-guardrails-and-hooks) · [19. Runs that wait for a person](#19-runs-that-wait-for-a-person-and-survive-a-crash)
   - [20. Watching and tracing](#20-watching-a-run-and-keeping-traces) · [21. Media](#21-embeddings-images-speech-and-video) ·
     [22. Testing](#22-testing-without-a-network-a-key-or-a-bill) · [23. Async](#23-async-code) ·
     [24. Knowledge](#24-knowledge-search-your-own-documents) · [25. Chains and templates](#25-chains-and-prompt-templates)
5. [Planned: designed but not built yet](#planned-designed-but-not-built-yet)
6. [Built for Africa](#built-for-africa-usable-worldwide)
7. [Learn more](#learn-more) · [Develop](#develop) · [Licence](#licence)

---

## What Orqestra is

Orqestra is a provider-agnostic SDK. You write your application once against one interface, and it grows from a single
model call into tools, agents, teams of agents, durable runs that wait for a person, and traced production systems,
without changing frameworks.

What makes it different:

- **Safe with money.** A tool marked as having side effects (a payment, a refund, an SMS) runs once. A repeat gets the
  first result back. A lost reply is looked up, never blindly retried, and the model is never told "failed" unless it is
  certain nothing happened. This was tested by interrupting payments 4,000 times at every point: never charged twice.
- **Spending limits that hold.** Each call reserves its worst-case cost before it is sent, so 500 calls at once against
  a $5 budget never spend more than $5, even across processes.
- **Costs you can trust.** Every answer carries its tokens and its price, with where that price came from. A cost is
  exact, an upper bound that says so, or `None` with the reason. It is never a guess and never a fake `$0`.
- **It keeps working when a model fails.** It retries what can pass (a busy server) and moves to the next model for what
  cannot (a wrong key), even while streaming, until the first word arrives.
- **Nothing is hidden.** Every model call, retry, fallback, tool call, approval and handoff is an event. Watch it live in
  the terminal, store it as a trace, and open it in a local web UI that works offline.
- **Light.** The base install is pure HTTP (`httpx2`) and `pydantic`. No vendor SDKs are needed to reach any provider.

---

## What is built, and what is planned

Orqestra is **early (version 0.x)**. This table is the honest state of each part. "Built" means tested; "Partial" means
built with known gaps; "Planned" means designed but not in the package yet: importing it will fail.

| Area | Status | Notes |
|---|---|---|
| Chat with 14 providers and any OpenAI-compatible server | **Built** | OpenAI, Gemini and Together checked live; the others pass the same 400-test suite against a simulated network |
| Streaming, typed output, images and documents in | **Built** | |
| Routing, retry, fallback, health tracking | **Built** | |
| Exact costs (LiteLLM prices, provider-reported costs, service tiers, audio, cache) | **Built** | |
| Budgets per run, user or tenant, across processes | **Built** | |
| Tools, the tool loop, guards, approvals, timeouts | **Built** | |
| Money safety: idempotency, outcome checks, undo | **Built** | |
| Ready-made toolkit (search, pages, Wikipedia, arXiv, files, data, HTTP, sandbox) | **Built** | the Python sandbox needs Docker |
| Provider-hosted tools (web search, code execution, file search) | **Built** | |
| Agents, sessions (memory, SQLite, Postgres, Redis), handoffs, agents as tools | **Built** | |
| MCP client (stdio and Streamable HTTP, 2026-07-28 and older revisions) | **Partial** | tested against fake servers; tools that ask for input mid-call are refused |
| Durable runs: pause for approval, resume days later in another process | **Partial** | SQLite checkpointer; Postgres checkpointer, replay and fork are planned |
| Guardrails and hooks | **Partial** | the hook system is built; ready-made guardrails are planned |
| Live console view, stored traces, OTLP export, local trace UI, `orqestra` CLI | **Built** | OTLP payload tested offline, not yet against LangSmith, Arize or Phoenix |
| Embeddings, images, speech, transcription, video | **Partial** | embeddings through OpenAI, Mistral, Together, Fireworks, Qwen, Ollama and Hugging Face; the other kinds through Hugging Face only. A knowledge base's embedding calls count in budgets and traces; direct `oq.embed` calls do not yet |
| Testing without network (`FakeProvider`) | **Built** | record and replay is planned |
| Chains (`>>`) and prompt templates | **Built** | [section 25](#25-chains-and-prompt-templates); not yet built on flows (no branches, loops or resume) |
| Flows (graphs) | **Planned** | [see below](#flows) |
| Knowledge (RAG): loaders, splitters (text, Markdown, 31 code languages, tokens, semantic), embeddings, five vector stores, dense, keyword and hybrid search, search as a tool | **Built** | Qdrant and Chroma tested against real servers (Docker, `chroma run`), not yet against Qdrant Cloud or Chroma Cloud; rerankers are planned |
| Long-term memory | **Planned** | [see below](#long-term-memory-and-rerankers) |
| Evaluations and datasets, versioned prompts | **Planned** | [see below](#evaluations-datasets-and-prompts) |
| Deep-agent harness, browser and computer use | **Planned** | [see below](#deep-agents-browser-and-computer-use) |
| Model proxy, cloud, fine-tuning, channels and payments | **Planned** | [see below](#proxy-cloud-fine-tuning-channels) |

Expect some public names to change before version 1.0. Every change is written down in the
[changelog](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/CHANGELOG.md).

---

## Install

You need **Python 3.11 or newer**.

```bash
pip install orqestra
```

> Until the first release is on PyPI, install from GitHub instead:
> `pip install "orqestra @ git+https://github.com/OlawoyeTaofeek/Orqestra.git"`

Every model provider works with the plain install. Optional extras add libraries for specific features:

| Extra | What it adds |
|---|---|
| `orqestra[postgres]` | a session store on PostgreSQL, for many machines |
| `orqestra[redis]` | a session store on Redis, with expiry |
| `orqestra[huggingface]` | embeddings, images, speech, transcription and video through Hugging Face |
| `orqestra[openai]`, `orqestra[anthropic]`, `orqestra[gemini]`, ... (one per provider) | nothing today: every provider already works with the plain install. The extras exist so the instruction stays valid if a provider ever needs a library of its own |
| `orqestra[pdf]` | reading PDFs into a knowledge base |
| `orqestra[qdrant]`, `orqestra[chroma]`, `orqestra[faiss]` | those vector stores for a knowledge base (the in-memory and SQLite stores need nothing) |
| `orqestra[pgvector]`, `orqestra[pinecone]`, `orqestra[weaviate]`, ... | **nothing yet.** Those stores are planned; each extra gets its library in the release that adds its store |

### Set your key

Keys are read from environment variables, so they never end up in your code or your config files:

```bash
export OPENAI_API_KEY="..."        # macOS and Linux
setx OPENAI_API_KEY "..."          # Windows (then open a new terminal)
```

You can also pass a key in code (`oq.Model("openai:gpt-4o-mini", api_key=...)`) or name the variable in a settings
file (`api_key: ${OPENAI_API_KEY}`). A plain key written in a settings file is refused.

Behind an antivirus or a company network that inspects HTTPS? Orqestra trusts the certificates your computer trusts,
as a browser does, so `CERTIFICATE_VERIFY_FAILED` should not happen. If it does, set `SSL_CERT_FILE` to your
organisation's certificate file.

---

## The guide, from first call to production

Each section builds on the one before. Most examples are complete programs; a few later ones reuse a tool defined
earlier (such as `find_order` from section 15), or stand for your own objects (`payments`, `db`).

### 1. Your first call

```python
import orqestra as oq

llm = oq.LLM("openai:gpt-4o-mini")
answer = llm.chat("In one sentence, what is an API?")

print(answer.text)                          # the reply
print(answer.provider, answer.model)        # who answered
print(answer.usage.input_tokens, answer.usage.output_tokens)
print(answer.cost_usd)                      # dollars, or None when the price is unknown
print(answer.usage.price_source)            # where the price came from: "provider", "litellm", "catalog", "yours"...
print(answer.latency_ms)                    # how long it took
```

`llm.chat` is synchronous and works in scripts, web handlers and Jupyter notebooks. In async code use
`await llm.achat(...)` ([section 23](#23-async-code)).

Options go straight into the call: `llm.chat("...", temperature=0.2, max_tokens=500)`.

### 2. Providers: change one string

A model is written `"provider:model"`. The provider's key comes from its environment variable.

| Provider | Prefix | Key variable | Example | Status |
|---|---|---|---|---|
| OpenAI | `openai` | `OPENAI_API_KEY` | `openai:gpt-4o-mini` | live tested |
| Gemini | `gemini` | `GEMINI_API_KEY` | `gemini:gemini-3.5-flash-lite` | live tested |
| Together | `together` | `TOGETHER_API_KEY` | `together:deepseek-ai/DeepSeek-V4.1-Flash` | live tested |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | `anthropic:claude-sonnet-5-5` | built |
| Groq | `groq` | `GROQ_API_KEY` | `groq:llama-3.3-70b-versatile` | built |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | `deepseek:deepseek-flash` | built |
| Mistral | `mistral` | `MISTRAL_API_KEY` | `mistral:<model>` | built |
| Fireworks | `fireworks` | `FIREWORKS_API_KEY` | `fireworks:<model>` | built |
| xAI | `xai` | `XAI_API_KEY` | `xai:grok-4.7` | built |
| Moonshot | `moonshot` | `MOONSHOT_API_KEY` | `moonshot:kimi-k3` | built |
| Qwen (Alibaba Cloud) | `qwen` | `DASHSCOPE_API_KEY` | `qwen:qwen-plus` | built |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | `openrouter:openai/gpt-4o-mini` | built |
| Hugging Face | `huggingface` | `HF_TOKEN` | `huggingface:openai/gpt-oss-120b` | built |
| Ollama (on your computer) | `ollama` | none | `ollama:llama3.2` | built |
| Your own server (vLLM, LM Studio, llama.cpp...) | a name you choose | yours | set up in `llm.yml` | built |

"Live tested" means proven against the real service with real keys. "Built" means it passes the same conformance suite
against a simulated network but has not yet been run with a real key. Model names change more often than providers: if
one is refused, check the provider's own list.

Before a request is sent, Orqestra checks it against what the model can do. An image sent to a text-only model is
refused locally, and nothing is billed:

```python
print(oq.catalog.capabilities_for("openai", "gpt-4o-mini"))   # images? tools? context window?
print(oq.catalog.price_for("openai", "gpt-4o-mini"))          # dollars per million tokens
```

### 3. Messages, system prompts and images

A prompt can be a string, or a list of messages:

```python
import orqestra as oq

llm = oq.LLM("openai:gpt-4o-mini")

answer = llm.chat([
    oq.system("You are a helpful shop assistant in Lagos. Answer in one sentence."),
    oq.user("Do you sell rice?"),
    oq.assistant("Yes, we sell 50 kg bags of rice."),
    oq.user("How much is one bag?"),
])
```

Images, audio and documents are parts of a message:

```python
photo = oq.ImagePart.from_url("https://example.com/receipt.jpg")
# or: oq.ImagePart.from_bytes(open("receipt.jpg", "rb").read(), media_type="image/jpeg")

answer = llm.chat([oq.user("What is the total on this receipt?", photo)])
```

### 4. Streaming

Show the answer while it is being written:

```python
import orqestra as oq

stream = oq.LLM("openai:gpt-4o-mini").stream("Tell me a short story about a market.")

for piece in stream.text():
    print(piece, end="", flush=True)

print("\ncost:", stream.response.cost_usd)     # the full response, once the stream is read
```

Iterating `stream` itself (instead of `stream.text()`) gives every event: `oq.TextDelta`, `oq.ReasoningDelta`, tool-call
pieces and usage. If a model fails before the first word, Orqestra retries or falls back to the next model, and your
loop never notices.

### 5. Typed output

Ask for a Pydantic model and get a checked object back:

```python
from pydantic import BaseModel

import orqestra as oq


class Order(BaseModel):
    customer: str
    quantity: int
    item: str


llm = oq.LLM("openai:gpt-4o-mini")
reply = llm.chat("Hello, my name is Chidi. Abeg send me 2 bags of rice.", response_format=Order)

order = reply.parsed
print(order.customer, order.quantity, order.item)    # Chidi 2 rice
```

If the model's answer does not match the schema, you get `oq.StructuredOutputError` with what was wrong. Agents
([section 15](#15-agents)) go further: they show the model its mistake and let it answer again.

### 6. When something goes wrong

Every error is an `oq.OrqestraError` with a message that says what happened and what to do:

| You see | It means |
|---|---|
| `MissingCredentialsError` | the key's variable is not set in this terminal |
| `AuthenticationError` | the key is wrong or expired |
| `UnknownProviderError` | the part before `:` is misspelt; the message lists the right names |
| `ModelNotFoundError` | the model name is wrong, or your account cannot use it |
| `ModelDeprecatedError` | the provider retired the model; the message names the replacement when the provider gives one |
| `RateLimitError` | too many requests; Orqestra already waited and retried |
| `ContextWindowExceededError` | the conversation is too long for this model |
| `BudgetExceededError` | a spending limit you set would be exceeded; nothing was sent |
| `PricingUnavailableError` | a cost limit is set and this model's price is unknown |

```python
try:
    answer = llm.chat("Hello")
except oq.errors.RateLimitError as error:
    print("Still busy after retries:", error)
except oq.OrqestraError as error:
    print("Something else:", error)
```

Provider errors are translated: you never have to catch an exception from a vendor library.

### 7. Several models: routing, retry and fallback

```python
import orqestra as oq

llm = oq.LLM(
    models=["openai:gpt-4o-mini", "gemini:gemini-3.5-flash-lite", "together:deepseek-ai/DeepSeek-V4.1-Flash"],
    routing=oq.Routing(strategy="cost"),              # try the cheapest model for this request first
    retry=oq.Retry(max_attempts=3),                   # retry a busy model up to 3 times
    fallback=oq.Fallback(order="cost", cooldown=60),  # then move on; skip a failed model for 60 seconds
)

answer = llm.chat("Hello!")
print(answer.provider, answer.route_reason)   # which model answered, and why it was chosen
print(answer.attempts)                        # every attempt, including retries and fallbacks
```

- **Routing** picks the first model: `"priority"` (your order) or `"cost"` (the cheapest estimate for this request).
  `max_cost_per_request` skips models whose estimate is too high.
- **Retry** repeats the *same* model for failures that can pass: timeouts, overloaded servers, rate limits (it reads
  `Retry-After`).
- **Fallback** moves to the *next* model for failures that will not pass on this one: a wrong key, a model that does
  not exist, a refusal. Unhealthy models are skipped for `cooldown` seconds.

Give models names and settings with `oq.Model`:

```python
llm = oq.LLM(models=[
    oq.Model("openai:gpt-4o-mini", id="fast", temperature=0.2),
    oq.Model("ollama:llama3.2", id="local", input_cost_per_mtok=0, output_cost_per_mtok=0),  # free: say so
])
llm.chat("Hello", model="local")      # pick one by name
```

### 8. A settings file (`llm.yml`)

Move models, routing and limits into a file and change them without touching code:

```yaml
# llm.yml
llm:
  max_tokens: 1500
  timeout: 30
  models:
    - id: fast
      model: openai:gpt-4o-mini
      api_key: ${OPENAI_API_KEY}          # always a ${VARIABLE}: a plain key is refused
    - id: backup
      model: gemini:gemini-3.5-flash-lite
      api_key: ${GEMINI_API_KEY}
  routing:
    strategy: cost
  retry:
    max_attempts: 3
  fallback:
    order: cost
    cooldown: 60

budget:                                   # limits for every run this client starts
  max_cost_usd: 1.0
  max_llm_calls: 20
```

```python
llm = oq.LLM()        # finds llm.yml in this folder or a parent folder
```

Orqestra looks for `orqestra.yaml`, `orqestra.yml`, `.orqestra.yaml`, `llm.yaml` or `llm.yml`.
`ORQESTRA_CONFIG=/path/to/file.yml` names one file, and `oq.load_settings("file.yml")` loads one in code. Your own
server goes under `providers:` with `type: openai_compat` and a `base_url`.

### 9. Costs you can trust

Every response says what it cost, where that price came from, and how sure it is:

```python
u = answer.usage
print(u.cost_usd)           # 3.3e-06, or None
print(u.price_source)       # "provider" | "yours" | "live" | "litellm" | "catalog"
print(u.price_checked_on)   # the date of that price
print(u.price_note)         # why a cost is unknown, or "upper bound: ..." when it may be too high
```

Where the price comes from, first match wins:

1. **The provider's own figure.** OpenRouter and xAI return what each call cost; Orqestra uses it as it is.
2. **Your price**: `oq.Model(..., input_cost_per_mtok=..., output_cost_per_mtok=...)` or the same fields in `llm.yml`.
3. **The provider's live price list** (Together, OpenRouter, Hugging Face) after `llm.refresh_prices()`.
4. **[LiteLLM's community price list](https://github.com/BerriAI/litellm)** (MIT licence). A snapshot ships with
   Orqestra and works offline; `oq.catalog.update_prices()` downloads the current one when you ask.
5. **Orqestra's own catalogue**, checked by hand against each provider's pricing page.

Orqestra prices what the call really used: the service tier that served it (priority, flex, batch), audio tokens,
reasoning tokens, cache reads, and five-minute, one-hour or extended cache writes, each at its own rate. When part of
a call has no known rate, the cost is `None` and `price_note` says why. When a cost might be slightly too high, for
example when the usage does not say which cache lifetime was used, it is labelled as an upper bound. It is never a
confident wrong number.

### 10. Spending limits that hold

A `Budget` caps a run, a customer or a whole tenant:

```python
import orqestra as oq

llm = oq.LLM("openai:gpt-4o-mini")
run = oq.RunContext(budget=oq.Budget(max_cost_usd=0.50, max_llm_calls=20))

answer = llm.chat("Hello!", context=run)
print(run.budget.cost_usd, run.budget.llm_calls)
```

- **Reserved before sending.** Each call reserves its worst-case cost first, then settles to the real cost. A call
  that could break the limit is refused with `BudgetExceededError` before anything is sent, and when the prompt is big,
  `max_tokens` is lowered to what is still affordable.
- **Nested.** `oq.Budget(max_cost_usd=5, parent=tenant_budget)`: a run's spend also counts against its customer's.
- **Shared across processes.** `store=oq.stores.SQLiteBudgetStore("budgets.db")` makes many workers share one limit.
- **Unknown prices.** A cost limit refuses a model whose price is unknown, because the limit could not be kept. Set
  `unpriced="allow"` to count such calls by tokens only.

Limits also exist for tokens (`max_input_tokens`, `max_output_tokens`, `max_total_tokens`) and tool calls
(`max_tool_calls`).

### 11. Tools: let the model use your functions

A tool is a Python function the model may ask to run. Type hints and the docstring tell the model how to call it.
`oq.ToolLoop` runs the tools and gives the results back to the model until it has an answer:

```python
import orqestra as oq


@oq.tool
def get_price(item: str) -> int:
    """Today's price of an item at the market, in naira."""
    return {"rice": 85000, "beans": 60000}.get(item.lower(), 0)


shop = oq.ToolLoop(oq.LLM("openai:gpt-4o-mini"), [get_price], max_steps=5, max_cost_usd=0.05)
result = shop.run("How much do 2 bags of rice and 1 bag of beans cost?")

print(result.text)
for done in result.executions:
    print(done.call.name, done.call.arguments, "->", done.result.content)
```

The arguments are checked against the function's types before it runs. A bad call goes back to the model as an error
it can fix. Tools can be sync or async, and options are set on the decorator:

```python
@oq.tool(timeout=10, retries=2, max_result_chars=4000, tags=["orders"])
async def track_parcel(tracking_id: str) -> dict:
    """Where a parcel is now."""
    ...
```

A tool that needs to know about its run takes a `ctx: oq.ToolContext` argument (the model never sees it): it carries
the run id, the idempotency key and your own objects (`ctx.deps`, see [section 15](#15-agents)).

**Rules for tools** (`guards=`): `oq.CallLimit(max_calls=5)`, `oq.AllowTools(["get_price"])`,
`oq.DenyTools(["delete_account"])`, `oq.ReadOnly()` (no tool with side effects), and `oq.ArgumentGuard(...)` to act on
specific arguments.

### 12. A person approves before anything risky

```python
import orqestra as oq


@oq.tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's status and amount."""
    return {"status": "delivered", "amount_ngn": 25000}


@oq.tool(side_effects=True, needs_approval=True)
def refund(order_id: str, amount_ngn: int) -> str:
    """Refund money to the customer."""
    return "refund sent"


class Manager:
    """Asks a person. Here it approves everything; in real life, ask on Slack, WhatsApp or a web page."""

    async def request(self, approval):
        print("Approve?", approval.tool_name, approval.arguments)
        return oq.ApprovalDecision(decision="approved", decided_by="Amaka")


shop = oq.ToolLoop(oq.LLM("openai:gpt-4o-mini"), [lookup_order, refund], approvals=Manager())
print(shop.run("My order ORD-1001 arrived broken. Please refund it.").text)
```

The person sees the **exact** arguments that will run. A decision can be `"approved"`, `"rejected"` (with a `reason` the
model reads and adapts to) or `"modified"` with changed `arguments`, which are checked against the tool's schema again.
With no approval handler, a tool that needs approval is refused, never run. For approvals that take hours or days, see
[section 19](#19-runs-that-wait-for-a-person-and-survive-a-crash).

### 13. Money safety: an action happens once

Mark any tool that changes something outside your program with `side_effects=True`. From then on:

| What happens | What Orqestra does |
|---|---|
| The tool succeeds | records the result under the call's idempotency key |
| The same call comes again (a resumed run, a model that repeats itself) | returns the first result; the tool does not run again |
| It fails and it is **certain** nothing happened (no connection, a 4xx refusal, invalid arguments) | tells the model it failed; it may try again |
| Anything else: a timeout, a connection dropped after sending, a 5xx, a crash | asks your `check` function; without one, stops with `ToolOutcomeUnknownError` |

Send the idempotency key to the other side, so the payment provider also refuses a repeat:

```python
@oq.tool(side_effects=True)
def charge(order_id: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
    """Charge the customer for an order."""
    return payments.charge(amount_ngn, idempotency_key=ctx.idempotency_key)
```

Let Orqestra look up an uncertain outcome instead of stopping:

```python
from orqestra.tools import Outcome, SideEffect


def find_charge(effect: SideEffect) -> Outcome:
    payment = payments.find(idempotency_key=effect.idempotency_key)
    if payment is None:
        return Outcome.not_done()                     # safe to run again, once, with the same key
    if payment.status == "pending":
        return Outcome.unknown("still pending")       # stop; a person decides
    return Outcome.done(f"charged {payment.amount}")  # the model is given this as the result


@oq.tool(side_effects=True, check=find_charge, idempotency_key=lambda args: f"charge:{args['order_id']}")
def charge(order_id: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
    """Charge the customer for an order (once per order, across every run)."""
    ...
```

Keep the records in a database so they survive restarts and are shared by workers:
`idempotency=oq.stores.SQLiteIdempotencyStore("runs.db")` on a `ToolLoop` or `Agent`. A tool can also declare an
`undo` function, and `undo_on_failure=True` reverses the actions of a run that fails halfway.

### 14. Ready-made tools, hosted tools and a code sandbox

`oq.toolkit` gives an agent tools it can use straight away:

```python
import orqestra as oq

agent = oq.Agent(
    "openai:gpt-4o-mini",
    instructions="Search, read a source page, then answer in two sentences and name your sources.",
    tools=[oq.toolkit.web_search, oq.toolkit.read_page, oq.toolkit.current_time(timezone="Africa/Lagos")],
    max_cost_usd=0.05,                          # model calls and paid searches together
)

result = agent.run("What is the Central Bank of Nigeria's current policy rate?")
print(result.text)
print([c.url for c in result.citations])       # every source the tools found or read
```

| Tool | What it does |
|---|---|
| `web_search` | Tavily, Exa, Brave, Firecrawl, your own SearXNG, DuckDuckGo or your own backend; typed results |
| `read_page` | a web page as Markdown, in parts for long pages |
| `wikipedia` | Wikipedia in any language: `wikipedia(language="sw")`, `"yo"`, `"ha"`, `"ig"`, `"zu"`, `"am"`... |
| `arxiv` | research papers with typed results |
| `files(folder=..., mode="read" or "write")` | read, list, search and (when allowed) write files in one folder only |
| `json_query`, `csv_query` | questions over JSON and CSV files (`"₦4000"` reads as a number) |
| `http_request(allow=[...])` | calls to the HTTP APIs you list; anything but GET needs approval |
| `calculator`, `current_time` | arithmetic without `eval`, and the time in a time zone |
| `ask_user`, `transcribe`, `finish(output_type=...)` | ask a person, speech to text, a typed final answer |
| `tavily()`, `exa()`, `firecrawl()` | every capability of one service as separate tools |
| `run_python(...)` | runs code the model writes in a Docker sandbox: no network, read-only, non-root, memory, CPU and time limits |

Everything a tool fetches from outside is marked as untrusted data for the model, and paid services reserve their price
on the run's budget before they are called. `oq.toolkit.all_safe()` returns every tool that changes nothing and needs no
key.

**Hosted tools** run on the model provider's side (its own web search, code execution or file search):

```python
agent = oq.Agent("openai:gpt-4o-mini", tools=[oq.hosted.web_search(fallback=oq.toolkit.web_search)])
```

On a provider that does not offer that tool, the `fallback` is used instead, so the same agent runs everywhere.

### 15. Agents

An `oq.Agent` is a model with instructions, tools and limits. Describe it once, then run it as often as you like:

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
print(result.cost_usd)     # every model call included
print(result)              # one line per step: each model call, tool call and result
```

`result` also has `messages` (the whole conversation), `steps`, `path` (the agents that ran), `usage`, `citations`,
`stop_reason` and `to_json()`.

**Typed answers.** With `output_type`, `result.output` is a checked object. If the model answers in prose, it is shown
its mistake and answers again (`output_retries`):

```python
from pydantic import BaseModel


class Ticket(BaseModel):
    topic: str
    urgent: bool


triage = oq.Agent("openai:gpt-4o-mini", output_type=Ticket)
ticket = triage.run("My blender arrived broken and I need it for a party tonight!").output
print(ticket.topic, ticket.urgent)
```

**Your own objects (`deps`).** Give a run a database handle or the signed-in customer. Tools read it as `ctx.deps`,
and it is never sent to the model:

```python
from dataclasses import dataclass


@dataclass
class Shop:
    db: "Database"
    phone: str


@oq.tool
def my_orders(ctx: oq.ToolContext[Shop]) -> list[str]:
    """The customer's recent orders."""
    return ctx.deps.db.orders_for(ctx.deps.phone)


agent = oq.Agent("openai:gpt-4o-mini", tools=[my_orders], deps_type=Shop)
agent.run("What did I order?", deps=Shop(db, "0803..."))
```

Instructions can also be a function of the run: `instructions=lambda ctx: f"You are helping {ctx.deps.name}."`.

**Conversations that continue (sessions).**

```python
agent = oq.Agent(
    "openai:gpt-4o-mini",
    session_store=oq.stores.SQLiteSessionStore("chats.db"),   # survives restarts; shared by every worker
    history=oq.History(max_turns=20, summarize=True),        # what the model sees; old turns are summarised
)

agent.run("My name is Amaka and I sell shoes.", session="whatsapp:+234803...")
agent.run("What do I sell?", session="whatsapp:+234803...")      # remembers, even after a restart
```

Stores: `InMemorySessionStore` (default), `SQLiteSessionStore`, `PostgresSessionStore` (`orqestra[postgres]`) and
`RedisSessionStore` (`orqestra[redis]`). All four pass one shared test suite: two simultaneous messages from one
customer never lose or interleave anything.

**Limits.** `max_rounds` (model calls, default 10), `max_cost_usd` (the whole run, all agents), `max_repeats` (stops a
model that loops), `tool_timeout`, and `timeout=` on a run. A limit raises by default; `on_limit="return"` gives the
partial result with `stop_reason` saying which limit was hit.

**Streaming and many inputs.**

```python
for item in agent.stream("Where is ORD-1001?"):
    if isinstance(item, oq.TextDelta):
        print(item.text, end="")

results = agent.batch(["Where is ORD-1?", "Where is ORD-2?"], max_concurrency=5)
```

### 16. Teams of agents

**Handoffs** pass the conversation to a specialist:

```python
billing = oq.Agent(
    name="billing",
    description="Questions about money: what a customer paid, totals, refunds.",   # the front desk reads this
    instructions="You are the billing assistant. Look orders up; never guess an amount.",
    tools=[find_order],
)
desk = oq.Agent("openai:gpt-4o-mini", name="front_desk",
                instructions="Hand money questions to billing.", handoffs=[billing])

result = desk.run("How much did I pay for ORD-1001?")
print(result.path)      # ('front_desk', 'billing')
```

A target with no model of its own uses the model of the agent that handed over. `oq.handoff(agent, input_type=Case)`
makes the handover carry a checked object. `max_visits` and `max_handoffs` stop agents passing work back and forth
forever.

**Agents as tools** ask a specialist and keep control:

```python
translator = oq.Agent(name="yoruba_translator", description="Translates English into Yoruba.",
                      instructions="Translate. Reply with the translation only.")
writer = oq.Agent("openai:gpt-4o-mini", instructions="Write shop notices in English and Yoruba.",
                  tools=[translator.as_tool()])
```

The specialist runs inside the caller's run: same budget, deadline and events, and its cost appears in the caller's
`result.cost_usd`.

### 17. MCP servers

Any [Model Context Protocol](https://modelcontextprotocol.io) server's tools plug into an agent:

```python
files = oq.mcp.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "./docs"])
remote = oq.mcp.http("https://example.com/mcp", headers={"Authorization": f"Bearer {token}"})

agent = oq.Agent("openai:gpt-4o-mini", tools=[find_order, files, remote])
try:
    agent.run("Which documents mention refunds?")
finally:
    agent.close()            # or: async with agent:
```

A local server does **not** get your environment variables, so your API keys stay with you. MCP tools follow the same
safety rules as your own: unless a server marks a tool read-only, a crash mid-call stops the run instead of guessing.
`only=[...]`, `exclude=[...]` and `approve=True` choose tools and require approval. The client speaks MCP 2026-07-28
and falls back to older revisions.

### 18. Guardrails and hooks

A **guardrail** checks text before it reaches the model, or before an answer reaches the customer. It can allow, warn,
redact or block:

```python
import re

import orqestra as oq


class HideBvn:
    """Hides an 11-digit BVN before the text leaves your computer."""

    name = "hide_bvn"

    async def check(self, content, *, stage):
        hidden = re.sub(r"\b\d{11}\b", "[BVN]", content)
        if hidden != content:
            return oq.GuardrailResult.redact(hidden, "BVN hidden")
        return oq.GuardrailResult.ok()


agent = oq.Agent("openai:gpt-4o-mini", input_guardrails=[HideBvn()])
agent.run("My BVN is 22123456789. Why was my transfer refused?")   # the model sees "[BVN]"
```

`output_guardrails=[...]` check the answer. A block raises `GuardrailViolationError`. Redaction happens before a message
is stored in a session.

**Hooks** run your code around every model and tool call (`run.start`, `llm.before`, `llm.after`, `llm.error`,
`tool.before`, `tool.after`, `tool.error`, `run.end`). They can change a request, answer from a cache, recover from an
error or block:

```python
hooks = oq.HookManager()


@hooks.before_llm(priority=10)
def cap_tokens(payload):
    if (payload.request.max_tokens or 0) > 2000:
        return oq.hooks.HookResult.replace(payload.request.evolve(max_tokens=2000))


llm = oq.LLM("openai:gpt-4o-mini", hooks=hooks)
```

A hook that crashes stops the run by default (fail closed). Mark logging hooks `critical=False` so their failures are
only reported.

### 19. Runs that wait for a person, and survive a crash

An approval can take days. With a checkpointer, a run that needs a decision **pauses** and is saved; it resumes later,
in any process, from the exact step:

```python
import orqestra as oq


@oq.tool(side_effects=True, needs_approval=True)
def pay(name: str, amount_ngn: int) -> str:
    """Send money to someone."""
    return f"paid {name} NGN {amount_ngn}"


agent = oq.Agent(
    "openai:gpt-4o-mini",
    tools=[pay],
    checkpointer=oq.stores.SQLiteCheckpointer("runs.db"),
    idempotency=oq.stores.SQLiteIdempotencyStore("runs.db"),
)

result = agent.run("Pay Ada NGN 5,000.", run_id="pay-ada")
if result.paused:
    waiting = result.pending_approvals[0]
    print(waiting.tool_name, waiting.arguments)         # pay {'name': 'Ada', 'amount_ngn': 5000}

# Hours or days later, in any process that opens the same database:
done = agent.resume("pay-ada", approvals={waiting.approval_id: True})   # or False, or an ApprovalDecision
print(done.output)
print(agent.runs(status="paused"))                       # everything still waiting
```

The run is saved after every tool round. A side-effecting tool that already ran is never run again, and the approved
call is checked against the tool's schema before anyone is asked, so nobody approves a call that cannot run.

### 20. Watching a run, and keeping traces

**Live in the terminal:**

```python
llm = oq.LLM("openai:gpt-4o-mini")
agent = oq.Agent(llm, tools=[oq.toolkit.web_search])

with oq.observability.ConsoleView(llm):
    agent.run("What changed in African mobile money this year?")
```

You see which agent is working, every model call with its streamed text, tokens and cost, every tool call with its
arguments and output, retries, fallbacks, approvals, and a cost table at the end.

**Stored traces, offline:**

```python
from orqestra.observability import OTLPExporter, SQLiteTraceStore

tracer = oq.observability.trace(llm, SQLiteTraceStore("traces.db"), project="support-bot")
# or send them to any OpenTelemetry backend:
# tracer = oq.observability.trace(llm, OTLPExporter.langsmith())     # also .arize(), .phoenix()
```

Every run becomes a tree of spans: the agent, each model call, each tool call, and nested specialists. Keys are masked
before anything is stored, and export runs in the background, so a slow exporter never slows a run.

Prompts and replies are kept only in development. With `environment` unset or `"development"`, `"dev"`, `"local"` or
`"test"`, and every sink on this machine, traces keep full content. Otherwise, for example `environment="production"`
or an OTLP backend on another host, they keep timings, tokens, costs and names, but no prompts. Pass
`capture="full"` or `capture="metadata"` to choose yourself.

**Read them from the command line, or open them in your browser:**

```bash
orqestra traces list --db traces.db
orqestra traces show <trace-id> --db traces.db
orqestra ui --db traces.db               # http://127.0.0.1:7860, works offline
```

The UI shows projects, a searchable trace list, each trace as a span tree with a waterfall, every model call's full
messages, costs per model, tool and agent, and sessions as conversations.

### 21. Embeddings, images, speech and video

Same `"provider:model"` strings, Hugging Face for now (`pip install "orqestra[huggingface]"`, key `HF_TOKEN`):

```python
import orqestra as oq

vectors = oq.embed("huggingface:BAAI/bge-m3").invoke(["first text", "second text"])
picture = oq.image("huggingface:black-forest-labs/FLUX.1-dev").invoke("a market in Lagos at dusk")
picture.save("market.png")
audio = oq.speak("huggingface:hexgrad/Kokoro-82M").invoke("Good morning")
text = oq.transcribe("huggingface:openai/whisper-large-v3").invoke("meeting.mp3")
```

These calls are not yet counted in budgets or traces. Other providers follow.

### 22. Testing without a network, a key or a bill

`FakeProvider` follows a script, so your tests run offline, fast and free, through the real client code:

```python
import orqestra as oq
from orqestra.testing import FakeProvider, Reply


@oq.tool
def lookup_order(order_id: str) -> dict:
    """Look up an order's status."""
    return {"status": "delivered"}


def test_order_lookup():
    fake = FakeProvider([
        Reply.tool("lookup_order", order_id="ORD-1"),     # first the model asks for a tool
        "Your order was delivered.",                      # then it answers
    ])
    llm = oq.LLM("fake:test", providers={"fake": fake})

    result = oq.ToolLoop(llm, [lookup_order]).run("Where is ORD-1?")

    assert result.text == "Your order was delivered."
    assert fake.requests[1].messages[-1].role == "tool"  # the tool's result was sent back
```

A `Reply` can carry usage, raise an error, or break a stream halfway, so you can test retries, fallbacks and budgets.
`oq.testing.FakeClock` makes time-based behaviour (cooldowns, approvals that wait days) testable instantly.

### 23. Async code

Every call has an async twin: `achat`, `astream`, `arun`, `aresume`, and an `Agent` can be awaited directly:

```python
import asyncio

import orqestra as oq


async def main():
    llm = oq.LLM("openai:gpt-4o-mini")
    answers = await asyncio.gather(*(llm.achat(f"Say hello in {lang}") for lang in ["Yoruba", "Hausa", "Igbo"]))
    for answer in answers:
        print(answer.text)

    agent = oq.Agent(llm)
    result = await agent("Say goodbye in Swahili.")
    print(result.output)


asyncio.run(main())
```

The sync versions work everywhere, including inside Jupyter's running event loop.

### 24. Knowledge: search your own documents

A knowledge base reads your files, cuts them into chunks, embeds them and stores them, then finds the right passages
by meaning and by exact words. Give the search to an agent and its answers cite where they came from.

```python
import orqestra as oq
from orqestra.knowledge import F, KnowledgeBase

kb = KnowledgeBase("shop-docs", embedder="openai:text-embedding-3-small")  # stored in a local SQLite file

kb.add("policies/")                  # .md .txt .html .csv .json .pdf, folders, or https:// pages
kb.add_text("We open 8am to 6pm, Monday to Saturday.", source="opening-hours")

for hit in kb.search("Can I return shoes after 10 days?", k=3):
    print(hit.rank, hit.source, hit.chunk.page, hit.text[:80])

kb.search("ORD-1001", mode="keyword")                    # exact codes and names
kb.search("delivery", filter=F("lang") == "yo")          # metadata filters, the same on every store

agent = oq.Agent(
    "openai:gpt-4o-mini",
    tools=[kb.as_tool("search_policies", "The shop's refund, delivery and warranty policies.")],
)
result = agent.run("My blender arrived broken. What can I do?")
print(result.output, [c.title for c in result.citations])
```

- **Search.** `mode="auto"` (the default) fuses meaning and words when the store can rank words (hybrid search);
  `"dense"`, `"keyword"` and `"hybrid"` choose one. `mmr=0.5` gives varied passages instead of near-copies.
- **Stores.** One interface, five stores. In-memory and SQLite need nothing; `FaissStore`, `QdrantStore` and
  `ChromaStore` come with their extras. Change one argument to move: `store=oq.knowledge.stores.QdrantStore(url=...)`.
  Qdrant ranks keywords itself (BM25) and works with Qdrant Cloud's strict mode; Chroma works with its tenants,
  databases and Chroma Cloud's limits. Other databases can be added by any package, without changing Orqestra
  (`orqestra.vector_stores` entry point).
- **Splitting.** Paragraphs and sentences in many scripts, Markdown sections, code in 31 languages, sizes in tokens,
  or cuts where the topic changes (`split.semantic`). Every chunk keeps its exact position for citations.
- **Adding is safe to repeat.** An unchanged document is skipped (nothing is paid for twice); a changed one replaces
  all of its old chunks. A collection remembers its embedding model and refuses another one.
- **Tenants.** With `attributes={"tenant": "shop-42"}` on the run context, a run adds and finds only that shop's
  documents. The tenant comes from your code; the search tool cannot widen it.
- **Safety and cost.** Passages reach the model marked as untrusted data, embedding calls count against the run's
  budget, and every search is a trace event (ids, sources and scores, not the question).
- **Offline.** `HashingEmbedder()` matches words with no model and no network, for tests and demos. For real meaning
  on a laptop with no internet, use a local model: `embedder="ollama:nomic-embed-text"`.

The full guide, with every store and option: [docs/guides/knowledge.md](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/guides/knowledge.md).

### 25. Chains and prompt templates

A **chain** joins steps with `>>`, each step's output becoming the next one's input: a template, a model, a parser,
a knowledge base, an agent, or your own function. Chains live in `orqestra.chains` (also `oq.chains`).

```python
from pydantic import BaseModel
from orqestra.chains import fn, parallel, parse, passthrough, template

summarise = template(system="You summarise for busy managers.", user="Summarise:\n{text}") >> llm >> parse()
summarise.invoke({"text": report})                    # the summary, as text

class Summary(BaseModel):
    title: str
    points: list[str]

structured = template("Summarise:\n{text}") >> llm >> parse(Summary)   # the model is asked for a Summary
structured.invoke({"text": report}).points

# RAG over your documents, with citations
answer = (
    parallel(context=kb.retriever(k=4) >> fn(oq.knowledge.format_hits), question=passthrough())
    >> template(system="Answer only from the numbered context and cite it like [1].",
                user="Context:\n{context}\n\nQuestion: {question}")
    >> llm
    >> parse()
)
answer.invoke("How long do refunds take?")
for text in answer.stream("How long do refunds take?"):   # the model's text as it is written
    print(text, end="")
```

- **Templates.** `{name}` placeholders, `{{` and `}}` for literal braces, `partial(...)` for values fixed in advance,
  `placeholder("history")` for a list of chat messages. A malformed placeholder (such as a JSON example written with
  single braces) is refused when the template is created; a missing value names what is missing. Values are inserted
  as they are, so text from a user or a document never becomes another placeholder.
- **Running.** `invoke` / `ainvoke`, `batch` / `abatch` (with `max_concurrency` and `return_exceptions`), `stream` /
  `astream`. `step(llm, temperature=0)` or `step(kb, k=4)` sets options on a step.
- **Production behaviour.** A chain runs in the active run context, so one `Budget` covers every model call in it;
  each step emits a `chain.step` trace event; a failing step raises its own error, with a note naming the step.

Chains are not yet flows: there are no branches, loops, human steps or resuming after a crash (see
[Flows](#flows)). The [chains notebook](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/examples/notebooks/chains_tutorial.ipynb)
explains every piece and builds a RAG over a PDF with a local and two cloud models; a
[second notebook](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/examples/notebooks/chains_vs_langchain.ipynb)
builds the same RAG with LangChain and compares them, and a
[third](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/examples/notebooks/orqestra_langchain.ipynb) measures both
on Qdrant with a labelled test set (retrieval scores, graded answers, agents, tenants, re-imports). Guide: [docs/guides/chains.md](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/guides/chains.md).

---

## Planned: designed but not built yet

These parts of Orqestra are designed, and their folders exist in the source tree, but **they are not in the package
yet**. Importing them fails. The code below shows the intended API, so you can see where the project is going; names
marked `(?)` are not final and anything here may change. The full designs are in the
[roadmap](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/ROADMAP.md) and the design documents linked below.

### Flows

**Flows** are typed graphs: branches, loops, parallel work, a `map` step that fans out over a list, and a human step
that pauses the flow. The same flow will be writable in Python and in YAML, exportable as a diagram, and replayable
from any saved step ("time travel"). Durable plain Python with `@oq.task` (?) is planned too, for work that does not
need a graph.

### Long-term memory and rerankers

**Long-term memory** (facts about a user, past episodes, what worked) will be separate from sessions, with `remember`
and `recall` tools that can require approval, built on the knowledge base above. **Rerankers** (Cohere, Jina, a local
cross-encoder), query rewriting, layout-aware PDF parsing (tables, formulas, figures), Word documents, knowledge bases in `llm.yml`, and stores for
pgvector and Pinecone are planned for the knowledge base.

### Evaluations, datasets and prompts

Datasets built from production traces, scorers (code, model-as-judge, human), experiments that compare models and
prompts on quality, cost and speed, a grader for the path an agent took (which tools, in what order), and a CI command
that fails a release on a regression. **Versioned prompts** (`oq.prompt("support-reply", label="production")` (?)) will
be fetched by name and label. Scores can already be attached to stored traces today (`store.add_score(...)`).

### Deep agents, browser and computer use

A **deep-agent harness** for long tasks: planning, a file workspace (memory, a confined local folder, or a sandbox),
skills, context management and sub-agents, started with one call:

```python
# PLANNED - not available yet
agent = oq.agents.deep(                                                   # (?)
    model="anthropic:claude-sonnet-5-5",
    instructions="You are a careful research assistant. Plan first. Save notes to files.",
    tools=[oq.toolkit.web_search, oq.toolkit.read_page],                  # these two exist today
)
```

([design](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/HARNESS_USAGE.md)) Also planned: a `Sandbox` interface
with Docker, E2B and Daytona backends, a sandboxed `bash` tool, **browser tools** (Playwright: navigate, read, click,
type) with approval before risky actions, screenshot-based **computer use**, and agent-to-agent (A2A) interop.

### Proxy, cloud, fine-tuning, channels

- **Model proxy.** One address and one key for your whole product. The proxy holds the provider keys and applies
  routing, budgets per customer key, rate limits and logging, using the same code as the SDK. Any OpenAI client will
  be able to call it. ([design](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/PROXY_USAGE.md))
- **Deploy an agent as an API**, and a hosted **cloud** with team trace views, an approvals inbox and a visual flow
  builder. ([design](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/CLOUD_ARCHITECTURE.md))
- **Fine-tuning and model hosting**: datasets from traces, training jobs, and serving the result behind the same
  `"provider:model"` string.
- **Channels and payments for Africa**: WhatsApp, SMS and USSD front ends; Paystack, Flutterwave and mobile-money tools
  built on the money-safety rules above; local-currency budgets with dated exchange rates.

---

## Built for Africa, usable worldwide

These needs shape every part of Orqestra, not an add-on at the end:

- **Unreliable networks.** Retries, fallback across providers, streams that recover before the first word, and runs
  that survive a crash and resume.
- **Money.** Payments that never happen twice, approvals before money moves, spending limits that hold under load, and
  costs that are never invented.
- **Low cost and local models.** Routing by cost, local models through Ollama, small dependencies, and an offline trace
  UI that needs no account.
- **Languages.** Wikipedia tools in Swahili, Yoruba, Hausa, Igbo, Zulu, Amharic and more; any model you choose.
- **Personal data.** Guardrails that hide a BVN or phone number before text leaves your computer; keys masked in every
  trace; `capture="metadata"` traces that keep no prompts.
- **Company networks and antivirus.** HTTPS trusts the certificates your computer trusts.

---

## Learn more

| Where | What |
|---|---|
| [Quickstart](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/quickstart.md) | your first answer in a few minutes |
| [Examples](https://github.com/OlawoyeTaofeek/Orqestra/tree/main/examples) | ten runnable programs: typed data, approvals, budgets, payments, agent teams, MCP, a travel assistant, a research desk |
| [Market-entry app](https://github.com/OlawoyeTaofeek/Orqestra/tree/main/apps/market_entry) | eight agents on three providers research African markets, compute in a sandbox, wait for approval and write a checked memo |
| [Insight Desk app](https://github.com/OlawoyeTaofeek/Orqestra/tree/main/apps/insight_desk) | three agents answer questions from real data, compute in Docker, wait for approval and keep every trace; Streamlit UI |
| [Notebook](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/notebooks/orqestra_learn.ipynb) | 24 lessons, from a first call to a full shop assistant |
| [Providers](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/providers.md) | every provider, its key, its status, and where prices come from |
| [Chains guide](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/guides/chains.md) | templates, `>>`, parsing, streaming, batches, budgets, and RAG with a knowledge base |
| [Agents guide](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/guides/agents.md) | agents, sessions, teams, MCP, limits, traces and durable runs in depth |
| [Toolkit guide](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/guides/toolkit.md) | every ready-made tool, search backends, bundles, hosted tools and the sandbox |
| [Money safety](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/guides/money_safety.md) | payments that never happen twice, and spending limits that hold |
| [Settings file](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/guides/yaml_config.md) | every option of `llm.yml` |
| [Public API](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/docs/api.md) | every public name and where it lives |
| [Architecture guide](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/ARCHITECTURE_GUIDE.md) | how Orqestra is built, the decisions behind it, and their trade-offs |
| [Roadmap](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/ROADMAP.md) | stages, exit gates, what is built and what is next |
| [Changelog](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/CHANGELOG.md) | what changed, release by release |

---

## Develop

```bash
git clone https://github.com/OlawoyeTaofeek/Orqestra.git
cd Orqestra
uv sync                                        # install, with the development tools
uv run pytest                                  # about 3,000 tests, offline, a few minutes
uv run mypy --strict src/orqestra              # types
uv run ruff check src/orqestra tests scripts examples
uv run python scripts/sync_exports.py          # after adding a public name
```

GitHub runs the same checks on every push and pull request, on Linux, Windows and macOS.

## Licence

[Apache 2.0](https://github.com/OlawoyeTaofeek/Orqestra/blob/main/LICENSE).
