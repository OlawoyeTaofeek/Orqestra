# Quickstart

From nothing to your first answer, then a model that uses your own Python functions. About ten minutes.

## 1. Install

You need Python 3.11 or newer.

```bash
pip install orqestra
```

Until the first release is on PyPI: `pip install "orqestra @ git+https://github.com/OlawoyeTaofeek/Orqestra.git"`.

## 2. Give it a key

Orqestra reads keys from the environment, so they never end up in your code. Pick one provider:

| Provider | Variable | Model to start with |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `openai:gpt-4o-mini` |
| Gemini (has a free tier) | `GEMINI_API_KEY` | `gemini:gemini-3.5-flash-lite` |
| Together | `TOGETHER_API_KEY` | `together:deepseek-ai/DeepSeek-V4.1-Flash` |
| Ollama (free, on your computer) | none | `ollama:llama3.2` |

```bash
export OPENAI_API_KEY="..."          # macOS and Linux
setx OPENAI_API_KEY "..."            # Windows; then open a new terminal
```

All providers: [providers.md](providers.md).

## 3. Ask something

Save this as `hello.py` and run `python hello.py`:

```python
import orqestra as oq

llm = oq.LLM("openai:gpt-4o-mini")
answer = llm.chat("In one sentence, what is an API?")

print(answer.text)
print(answer.usage.input_tokens, "tokens in,", answer.usage.output_tokens, "out, cost $", answer.cost_usd)
```

`answer` holds more than the text: tokens, cost, time, which model answered and why. To use another company's model,
change only the string.

## 4. Show the answer while it is written

```python
import orqestra as oq

stream = oq.LLM("openai:gpt-4o-mini").stream("Tell me a short story about a market.")

for piece in stream.text():
    print(piece, end="", flush=True)

print("\ncost $", stream.response.cost_usd)
```

## 5. Let the model use your functions

A **tool** is a Python function the model may ask to run. Type hints and the docstring tell it how. `ToolLoop` runs the
tools and gives the results back to the model until it has an answer.

```python
import orqestra as oq


@oq.tool
def get_price(item: str) -> int:
    """Today's price of an item at the market, in naira."""
    return {"rice": 85000, "beans": 60000}.get(item.lower(), 0)


shop = oq.ToolLoop(oq.LLM("openai:gpt-4o-mini"), [get_price])
result = shop.run("How much do 2 bags of rice and 1 bag of beans cost?")

print(result.text)
for done in result.executions:
    print(done.call.name, done.call.arguments, "->", done.result.content)
```

## 6. When something goes wrong

Every error is an `oq.OrqestraError` with a clear message:

| You see | It means |
|---|---|
| `MissingCredentialsError` | the key's variable is not set in this terminal |
| `AuthenticationError` | the key is wrong or expired |
| `UnknownProviderError` | the part before `:` is misspelt; the message lists the right names |
| `ModelNotFoundError` | the model name is wrong, or your account cannot use it |
| `RateLimitError` | too many requests; Orqestra already waited and tried again |
| `CERTIFICATE_VERIFY_FAILED` | your computer inspects HTTPS (an antivirus, a company network). Orqestra trusts what your computer trusts; if it still fails, set `SSL_CERT_FILE` to your organisation's certificate file |

A model that thinks before answering can return an empty answer when `max_tokens` is small: it used them all on
thinking. Orqestra logs a warning that says so. Give such models 1,000 tokens or more.

## Next

- [`examples/`](../examples): typed data, approvals before refunds, several models with a spending limit, a team of
  agents, MCP tools.
- [Agents](guides/agents.md): agents with tools and memory, teams of agents, MCP servers.
- [Money safety](guides/money_safety.md): payments that never happen twice, spending limits that hold.
- [`notebooks/orqestra_learn.ipynb`](../notebooks/orqestra_learn.ipynb): 24 lessons, each explained.
- [Public API](api.md): every name and where it lives.
