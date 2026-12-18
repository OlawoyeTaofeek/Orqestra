# Settings in a file

Put models, routing, retries and limits in a file, and change them without touching code. Keys stay in the
environment: a file names them with `${VARIABLE}`.

## Where Orqestra looks

`oq.LLM()` with no model looks for the first of these, in the current folder and then in each parent folder:
`orqestra.yaml`, `orqestra.yml`, `.orqestra.yaml`, `llm.yaml`, `llm.yml`.

- `ORQESTRA_CONFIG=/path/to/file.yml` names one file instead.
- `~/.orqestra/config.yaml` (or `$ORQESTRA_HOME/config.yaml`) holds your personal defaults, under the project's file.
- `oq.load_settings("path/to/file.yml")` loads one file in code.

## A complete example

```yaml
llm:
  max_tokens: 1500
  timeout: 30

  models:
    - id: fast
      model: openai:gpt-4o-mini
      api_key: ${OPENAI_API_KEY}
    - id: backup
      model: gemini:gemini-3.5-flash-lite
      api_key: ${GEMINI_API_KEY}
    - id: local
      model: ollama:llama3.2
      input_cost_per_mtok: 0      # it runs on your computer: say so, or a cost limit refuses a model with no price
      output_cost_per_mtok: 0

  routing:
    strategy: cost              # cost: the cheapest for each question first | priority: the order above
    max_cost_per_request: 0.05  # skip models whose estimated cost is higher

  retry:
    max_attempts: 3             # tries on the same model, for failures that can pass
    respect_retry_after: true

  fallback:
    order: cost                 # which model next after a failure: cost | priority | [fast, backup]
    cooldown: 60                # skip a failed model for this many seconds

budget:                         # limits for every run this client starts by itself
  max_cost_usd: 1.0
  max_llm_calls: 20
  unpriced: block               # a model with no known price: block (default) or allow (count its tokens only)
```

```python
import orqestra as oq

llm = oq.LLM()                                           # finds llm.yml
answer = llm.chat("Hello!")
print(answer.provider, answer.route_reason)
```

`llm.example.yml` in the repository shows every option with a comment.

**The `budget:` section** applies to every run the client starts by itself: `llm.chat(...)` without a `context`, and
each `ToolLoop` run. A `RunContext` you pass keeps its own budget. Each call reserves its worst case before it is
sent, so the limits hold even for calls running at the same time; see [money safety](money_safety.md).

## Rules that protect you

- A key written in plain text in the file is refused with `SecretInConfigError`, and the message never repeats it.
- `${VARIABLE}` that is not set stops loading with a clear error. `${VARIABLE:-default}` gives a default.
- An unknown setting is an error, so a typo cannot be ignored without anyone noticing.
- Code wins over the file: `oq.LLM(models=[...])` replaces the models of the file for that client.
