# Providers

Write a model as `"provider:model"`. The provider's key is read from its environment variable; you can also pass it
in code with `oq.Model("openai:gpt-4o-mini", api_key=...)`, or name the variable in `llm.yml` with `${VARIABLE}`.

Every provider below works with the plain install: they all speak HTTP, which the base install covers. Each also has
an extra of the same name (`pip install "orqestra[anthropic]"`) that installs nothing today. It keeps that
instruction valid if a provider ever needs a library of its own. `orqestra[huggingface]` is the exception: it adds
Hugging Face's client for embeddings, images, speech and video (chat works without it).

| Provider | Prefix | Key variable | Example model | Status |
|---|---|---|---|---|
| OpenAI | `openai` | `OPENAI_API_KEY` | `openai:gpt-4o-mini` | **live tested** |
| Gemini | `gemini` (or `google`) | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini:gemini-3.5-flash-lite` | **live tested** |
| Together | `together` | `TOGETHER_API_KEY` | `together:deepseek-ai/DeepSeek-V4.1-Flash` | **live tested** |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | `anthropic:claude-sonnet-5-5` | built |
| Groq | `groq` | `GROQ_API_KEY` | `groq:llama-3.3-70b-versatile` | built |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | `deepseek:deepseek-flash` | built |
| Mistral | `mistral` | `MISTRAL_API_KEY` | `mistral:<model>` | built |
| Fireworks | `fireworks` | `FIREWORKS_API_KEY` | `fireworks:<model>` | built |
| xAI | `xai` | `XAI_API_KEY` | `xai:grok-4.7` | built |
| Moonshot | `moonshot` | `MOONSHOT_API_KEY` | `moonshot:kimi-k3` | built |
| Qwen (Alibaba Cloud) | `qwen` (or `dashscope`) | `DASHSCOPE_API_KEY` | `qwen:qwen-plus` | built |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | `openrouter:openai/gpt-4o-mini` | built |
| Hugging Face | `huggingface` | `HF_TOKEN` | `huggingface:openai/gpt-oss-120b` | built |
| Ollama (on your computer) | `ollama` | none | `ollama:llama3.2` | built |
| Any OpenAI-compatible server | a name you choose, set up in `llm.yml` (below) | yours | vLLM, LM Studio, llama.cpp ... | built |

**live tested** means proven on the real service with real keys (most recently 2026-12-17: chat, streaming, tool
calls, the tool loop, typed output and usage). **built** means it passes the same 400-test conformance suite against a
simulated network, but has not been run with a real key yet. A model name changes more often than the provider: check
the provider's own list if one is refused.

## What each model can do, and what it costs

Orqestra ships a catalogue of models with their prices and abilities, and checks a request against it **before** it is
sent: an image sent to a model that reads only text is refused, and nothing is billed.

```python
import orqestra as oq

print(oq.catalog.price_for("openai", "gpt-4o-mini"))            # dollars per million tokens
print(oq.catalog.capabilities_for("openai", "gpt-4o-mini"))     # images? tools? context window?
```

### Where prices come from

A cost is either what the provider will bill, an **upper bound** that says so, or `None` with the reason. It is never
a guess. `usage.price_note` explains anything that is not exact.

When the provider reports what a call cost, that number is used as it is (`usage.price_source == "provider"`):
OpenRouter returns `usage.cost` with every response and xAI returns `usage.cost_in_usd_ticks`. OpenRouter states the
cost in its credits. Its usage-accounting page (read 2026-12-20) does not give their dollar value; Orqestra
counts one credit as one US dollar.

Otherwise the first source that knows the model's price is used:

| Order | Source | `usage.price_source` |
|---|---|---|
| 1 | **Your own price**: `oq.Model("together:some/model", input_cost_per_mtok=0.2, output_cost_per_mtok=0.6)` or the same fields in `llm.yml` | `"yours"` |
| 2 | **The provider's live price list**, for Together, OpenRouter and Hugging Face, after `llm.refresh_prices()` | `"live"` |
| 3 | **LiteLLM's price list** ([BerriAI/litellm](https://github.com/BerriAI/litellm), MIT licence), maintained by its community and updated several times a day | `"litellm"` |
| 4 | **Orqestra's own `models.json`**, checked by hand against each provider's pricing page | `"catalog"` |

A model none of them prices shows its cost as `None`, never as `0`. Every response says where its price came from and
when that price was last checked:

```python
r = llm.chat("hi")
r.usage.cost_usd, r.usage.price_source, r.usage.price_checked_on   # 2.1e-05, 'litellm', datetime.date(2026, 12, 19)
```

What is priced, and when a cost is unknown or an upper bound:

| The call used | Charged at | If that rate is not known |
|---|---|---|
| A service tier (`priority`, `flex`, `batch` ...), as reported by the provider, or as requested when none is reported | That tier's own rates | Unknown. Also unknown when the provider reports a different tier from the one requested (OpenAI reports a `fast` request as `priority`, but bills it at its own rate). |
| Audio tokens, in or out, cached or not | The audio rates | Unknown |
| Reasoning tokens | The reasoning rate, where the model has one; otherwise the output rate | n/a |
| Cache writes | The cache-write rate (five-minute, one-hour or extended, as the usage reports) | Unknown |
| A longer cache lifetime (`CacheControl(ttl="1h")`, OpenAI's `prompt_cache_retention`) and usage that does not split writes by lifetime | Every write at the longest lifetime's rate: an **upper bound** | Unknown |
| Cache reads | The cache-read rate (with cache hints, the higher of the automatic and explicit rates where they differ: an **upper bound**) | Charged at the input rate: an **upper bound** |
| A long prompt | The long-prompt rates | Unknown past the last known step |
| Something billed per image, per second or per character, or a hosted tool with no known price | n/a | Unknown |

A budget with a cost limit reserves a call on the tier it asks for, at that tier's price. If that price is unknown, the
budget refuses the call before it is sent, unless `unpriced="allow"`.

How LiteLLM's prices reach you:

- **A snapshot ships with Orqestra**, so prices work offline. It keeps only the providers Orqestra has and every
  cost field, with the upstream commit and date. A weekly workflow refreshes it and opens a pull request, and a
  person checks the changes before they ship.
- **`oq.catalog.update_prices()` downloads the current list** when you ask, saves it under `~/.orqestra/catalogs/`
  and uses it from then on. Nothing is downloaded unless you call it.
- **`oq.catalog.set_price_sources("catalog")`** turns LiteLLM off, and `set_price_sources("catalog", "litellm")` puts
  Orqestra's own list first.

Neither list is guaranteed: both are kept by people. `python scripts/litellm_prices.py compare` shows every model
where they disagree. On 2026-12-19 they agreed on 88 models, and of the 6 that differed, the official pricing pages
showed LiteLLM right on 5 (those entries in `models.json` are now corrected). The sixth, Qwen's
`qwen-plus-2025-07-14`, costs $1.20 per million output tokens without thinking and $4.00 with it. LiteLLM records the
first, Orqestra's list the second, and neither can tell which mode a call used, so set your own price if you use
thinking mode with it.

## Embeddings, images, speech and video

`oq.embed`, `oq.image`, `oq.speak`, `oq.transcribe` and `oq.video` work through Hugging Face today
(`pip install "orqestra[huggingface]"`). Other providers follow.

## Your own server, or any OpenAI-compatible service

Give it a name under `providers:` in `llm.yml`, then use that name as the prefix:

```yaml
llm:
  models:
    - id: mine
      model: myserver:qwen3                  # "myserver" is the name chosen below
providers:
  myserver:
    type: openai_compat
    base_url: http://localhost:8000/v1
    api_key: ${MY_SERVER_KEY:-none}          # a server without keys still needs a value here
```

Its price is unknown unless you add `input_cost_per_mtok` and `output_cost_per_mtok` to the model.

## A provider that is not listed

If it does not speak the OpenAI API, implement the
`oq.protocols.ChatProvider` interface and register it with `oq.providers.register_provider`.
