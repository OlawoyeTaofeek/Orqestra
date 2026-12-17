# Orqestra SDK

Provider-agnostic Python AI SDK and platform, built so that AI apps, integrations and agents are very easy to build, especially for African businesses, while keeping deep functionality: strict typing, full traceability, durable runs.

Status: work in progress. Built so far: the LLM layer (providers, routing, retry, fallback, structured output, cost), tools and approvals, the tool loop (`oq.ToolLoop`), guardrail hooks, events. Everything else is planned.

## Documents

| File | What it is |
|---|---|
| `ROADMAP.md` | stages, exit gates, what is built and what is not |
| `TOOLKIT_USAGE.md` | toolkit, `Agent` signature, naming decisions, open questions |
| `HARNESS_USAGE.md` | how the deep-agent harness will look when built (design target) |
| `TRACING_USAGE.md` | client, tracing, local and cloud configuration (design target) |
| `TRACING_REFERENCE.md` | every tracing type, argument, return value, store schema and cloud wire format |
| `CLOUD_ARCHITECTURE.md` | cloud design and decisions |
| `FRAMEWORK_INTEGRATIONS.md` | later layer: trace, evaluate and deploy agents built with the Claude Agent SDK, OpenAI Agents SDK, LangChain/LangGraph, smolagents, CrewAI (design target) |
| `HARDENING.md` | tests that must pass before each gate |
| `reflective-research/` | the first reference application and its stage guide |

To try everything built so far, run `notebooks/orqestra_full_test.ipynb` (offline and free; live calls are behind a switch).

Model strings use `"provider:model"`, for example `openai:gpt-4o-mini`.
