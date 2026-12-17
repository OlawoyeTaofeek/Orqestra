# Providers

Write a model as `"provider:model"`. The provider's key is read from its environment variable; you can also pass it
in code with `oq.Model("openai:gpt-4o-mini", api_key=...)`, or name the variable in `llm.yml` with `${VARIABLE}`.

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

Prices in the catalogue can go out of date. Providers that publish their prices (Together, OpenRouter, Hugging Face)
can be asked at start-up with `llm.refresh_prices()`, and your own price always wins:
`oq.Model("together:some/model", input_cost_per_mtok=0.2, output_cost_per_mtok=0.6)`. A model without a known price
shows its cost as `None`, never as `0`.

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
