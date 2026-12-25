# Orqestra

One Python SDK for many AI models, with tools, approvals, budgets, retries and fallback built in.

Built for Africa, usable worldwide: it is made for apps where an AI handles real customers and real money, on networks
that are not always reliable.

```python
import orqestra as oq

llm = oq.LLM("openai:gpt-4o-mini")
answer = llm.chat("Say good morning in Yoruba.")

print(answer.text)        # for example: E kaaro
print(answer.cost_usd)    # what this call cost, worked out for you
```

Change `"openai:gpt-4o-mini"` to `"gemini:gemini-3.5-flash-lite"` or `"together:deepseek-ai/DeepSeek-V4.1-Flash"` and
nothing else changes.

> **Status: early.** Models, streaming, typed output, routing, retry, fallback, budgets, tools, approvals, guardrails,
> payment safety, agents, teams of agents, sessions and MCP are built and tested. Saved runs, RAG and tracing are next
> (see `SCOPE.md`).
> Expect changes before version 1.0.

## Why Orqestra

- **Safe with money.** A payment, refund or message happens once. A repeat gets the first result back. A lost reply
  is looked up with your `check` function instead of being retried, and the model is never told "failed" unless it is
  certain nothing happened. Proven by interrupting payments 4,000 times at every point: never charged twice.
- **Spending limits that hold**, per run, per customer or across workers. Each call reserves its worst case before it
  is sent, so 500 calls at once against $5 never spend more than $5.
- **It keeps working when a model fails.** It retries what can pass (a busy server), and moves to the next model
  for what cannot (a wrong key), even while streaming, until the first word.
- **Costs are always visible.** Every answer carries its tokens and price. An unknown price is shown as unknown, never
  as $0.
- **Private data stays private.** Guardrails can hide a BVN or phone number before the text leaves your computer.
- **Nothing is hidden.** Every model call, retry, fallback and tool call is an event you can read.
- **Ready-made tools.** `oq.toolkit`: web search, page reading, Wikipedia in any language, arXiv, files, the time,
  arithmetic. Results carry their sources (`result.citations`), and paid searches count in the run's budget.
- **Agents and teams.** An `oq.Agent` with tools, typed answers and memory; a front desk that hands money questions to
  billing; a specialist used as a tool. Any MCP server's tools plug in. The same agent runs on every provider.
- **Free to test.** A pretend model follows your script, so your tests need no network, no key and no money.

## Install

Python 3.11 or newer.

```bash
pip install "orqestra @ git+https://github.com/OlawoyeTaofeek/Orqestra.git"
```

Orqestra is not on PyPI yet; `pip install orqestra` will work after the first release ([how releases are made](docs/releasing.md)).

Every model provider works with the plain install. Optional extras add libraries for specific features:

| Extra | Adds |
|---|---|
| `postgres`, `redis` | Session stores shared by several machines |
| `huggingface` | Embeddings, images, speech and video through Hugging Face |
| one per provider, such as `anthropic`, `gemini`, `groq` | Nothing yet: every provider already works with the plain install |
| `pgvector`, `qdrant`, `chroma`, `pinecone`, `weaviate`, `milvus`, `lancedb`, `faiss`, `elasticsearch`, `opensearch`, `mongodb`, `azure-search`, `turbopuffer`, `vespa` | **Nothing yet.** Vector stores are planned, not built; each extra gets its library in the release that adds its store |

Then set the key of the provider you use, for example `OPENAI_API_KEY`. Keys are read from the environment and are
never written in code or config files. The [provider guide](docs/providers.md) lists every provider and its variable.

## A taste of what it can do

### Typed data instead of text

```python
from pydantic import BaseModel

import orqestra as oq


class Order(BaseModel):
    customer: str
    quantity: int
    item: str


llm = oq.LLM("openai:gpt-4o-mini")
order = llm.chat("Hello, my name is Chidi. Abeg send me 2 bags of rice.", response_format=Order).parsed
print(order.customer, order.quantity, order.item)    # Chidi 2 rice
```

### Tools, with a person approving before money moves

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
    async def request(self, approval):
        return oq.ApprovalDecision(decision="approved", decided_by="Amaka")


shop = oq.ToolLoop(oq.LLM("openai:gpt-4o-mini"), [lookup_order, refund], approvals=Manager())
result = shop.run("My order ORD-1001 arrived broken. Please refund it.")
print(result.text)
```

### An agent team that remembers the customer

```python
import orqestra as oq


@oq.tool
def find_order(order_id: str) -> dict:
    """Look up an order: the item and what the customer paid."""
    return {"item": "blender", "paid_ngn": 25000}


billing = oq.Agent(name="billing", description="Questions about money.", tools=[find_order])
desk = oq.Agent("openai:gpt-4o-mini", name="front_desk", instructions="Hand money questions to billing.", handoffs=[billing])

print(desk.run("I'm Amaka. What did I pay for ORD-1001?", session="amaka").path)   # ('front_desk', 'billing')
print(desk.run("What is my name?", session="amaka").output)                       # Your name is Amaka.
```

### Several models, the cheapest first, with a spending limit

```python
import orqestra as oq

llm = oq.LLM(
    models=["openai:gpt-4o-mini", "gemini:gemini-3.5-flash-lite"],
    routing=oq.Routing(strategy="cost"),
    retry=oq.Retry(max_attempts=2),
)
run = oq.RunContext(budget=oq.Budget(max_cost_usd=0.50))
answer = llm.chat("Hello!", context=run)
print(answer.provider, answer.route_reason)
```

## Learn

| Where | What |
|---|---|
| [Quickstart](docs/quickstart.md) | your first answer in a few minutes |
| [`examples/`](examples) | ten programs you can run; 09 is a travel-weather assistant and 10 a research desk (three agents, live sources, a cited report) |
| [`apps/market_entry`](apps/market_entry) | a multi-agent application: eight agents on three providers research African markets on the web and in real data, compute in a sandbox, wait for approval, and write a checked market-entry memo; every step is visible in `orqestra ui` |
| [`apps/insight_desk`](apps/insight_desk) | a complete application: three agents answer questions about African countries from real data, compute in a Docker sandbox, wait for a person to approve, and store every trace; Streamlit UI |
| [`notebooks/orqestra_learn.ipynb`](notebooks/orqestra_learn.ipynb) | 24 lessons, from a first call to a full shop assistant, on real models |
| [Providers](docs/providers.md) | every provider, its key and its status |
| [Settings file](docs/guides/yaml_config.md) | models, routing and limits in `llm.yml` |
| [Agents](docs/guides/agents.md) | agents, teams of agents, sessions, MCP servers and limits |
| [Toolkit](docs/guides/toolkit.md) | ready-made tools, service bundles (Tavily, Exa, Firecrawl) and provider-hosted tools |
| [Money safety](docs/guides/money_safety.md) | payments that never happen twice, and spending limits that hold |
| [Public API](docs/api.md) | every public name, and where it lives |

## Providers

OpenAI, Anthropic, Gemini, Together, Groq, DeepSeek, Mistral, Fireworks, xAI, Moonshot, Qwen, OpenRouter, Hugging Face,
Ollama (local models), and any server that speaks the OpenAI API. Every one passes the same test suite against a
simulated network; see [docs/providers.md](docs/providers.md) for which ones are also proven with real keys.

## Project documents

| File | What it is |
|---|---|
| `SCOPE.md` | the big picture: features from LangChain/LangGraph, LlamaIndex and Pydantic AI, what we do better, status and build order |
| `ROADMAP.md` | stages, exit gates, what is built and what is not |
| `ARCHITECTURE.md` | the rules every line of code follows |
| `CHANGELOG.md` | what changed, release by release |
| [docs/](docs/) | guides and the API reference |

## Develop

```bash
uv sync                                       # install, with the development tools
uv run pytest                                 # about 2,950 tests, offline, a few minutes
uv run mypy --strict src/orqestra             # types
uv run ruff check src/orqestra tests scripts examples
uv run python scripts/sync_exports.py         # after adding a public name
```

GitHub runs the same checks on every push and pull request, on Linux, Windows and macOS.

## Licence

[Apache 2.0](LICENSE).
