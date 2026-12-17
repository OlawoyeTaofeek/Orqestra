# Orqestra Proxy in production

How a chatbot, an agent or a whole product looks when it calls models through the Orqestra Proxy (the model gateway).

**Status: design target.** Nothing in `orq proxy` is built yet (ROADMAP section 10.0). What is built today and used below: `LLM`, `Model`, `Routing`, `Retry`, `Fallback`, `Budget`, `@oq.tool`, `llm.yml`. Names marked `(?)` are not final. The proxy is a thin server around the same code the SDK uses, so the SDK and the proxy always behave the same way.

---

## 1. What the proxy is for

Your app calls **one address with one key**. The proxy holds the real provider keys and does the rest.

```
 chatbot / agent / any OpenAI client
              |   one key: orq-live-...
              v
   +-----------------------------+
   |       Orqestra Proxy        |   aliases, routing, fallbacks, caching,
   |  keys, limits, budgets,     |   rate limits, guardrails, spend,
   |  guardrails, logs, traces   |   logs, prompts, batches, pass-through
   +-----------------------------+
      |        |        |       |
   OpenAI  Anthropic  Qwen   Together ...  (real keys live only here)
```

Use the proxy when: several apps or teams share provider keys; each customer or team needs its own limit and budget; you want one place for logs, spend and guardrails; or the app is not written in Python. Use the SDK directly (`oq.LLM("openai:gpt-4o")`) for a script, a notebook or a single app: it works with or without the proxy.

---

## 2. Run it: one more container

```yaml
# docker-compose.yml
services:
  orq-proxy:
    image: orqestra/proxy:latest              # (?)
    command: ["orq", "proxy", "--config", "/app/proxy.yml"]
    ports: ["4000:4000"]
    env_file: .env                            # provider keys and the admin key live here, never in git
    volumes: ["./proxy.yml:/app/proxy.yml:ro"]
    depends_on: [postgres, redis]
  postgres:
    image: postgres:16
    environment: { POSTGRES_PASSWORD: "${PG_PASSWORD}" }
    volumes: ["pg:/var/lib/postgresql/data"]
  redis:
    image: redis:7
  app:
    build: .
    environment:
      ORQ_PROXY_URL: http://orq-proxy:4000/v1
      ORQ_PROXY_KEY: ${APP_PROXY_KEY}         # a virtual key, not a provider key
volumes: { pg: {} }
```

```
# .env  (provider keys are read by the proxy only)
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
DASHSCOPE_API_KEY=...
TOGETHER_API_KEY=...
ORQ_ADMIN_KEY=...                             # to create keys; never given to an app
DATABASE_URL=postgresql://postgres:${PG_PASSWORD}@postgres/orq
REDIS_URL=redis://redis:6379
```

---

## 3. `proxy.yml`: aliases, limits, cache, guardrails

It reuses the same `models`, `routing`, `retry` and `fallback` blocks as `llm.yml`, so nothing is learned twice.

```yaml
proxy:
  models:                                     # the real models
    - { id: gpt4o-mini, model: "openai:gpt-4o-mini",          api_key: "${OPENAI_API_KEY}" }
    - { id: gpt4o,      model: "openai:gpt-4o",               api_key: "${OPENAI_API_KEY}" }
    - { id: claude,     model: "anthropic:claude-sonnet-4-5", api_key: "${ANTHROPIC_API_KEY}" }
    - { id: qwen-plus,  model: "qwen:qwen-plus",              api_key: "${DASHSCOPE_API_KEY}", region: intl }

  aliases:                                    # the names your apps use (apps never see provider names)
    smart:   { models: [gpt4o, claude],        strategy: priority }
    cheap:   { models: [gpt4o-mini, qwen-plus], strategy: cost }
    chat-ng: { models: [qwen-plus, gpt4o-mini], strategy: fastest }       # (?) a name per product

  retry:    { max_attempts: 3, respect_retry_after: true }
  fallback: { enabled: true, cooldown: 60 }

  limits:                                     # the defaults; a key can set its own
    provider: { openai: { rpm: 3000, tpm: 2000000 } }                    # stay under the provider's own limit
    key:      { rpm: 60, max_concurrent: 5 }

  cache:
    exact:    { enabled: true, ttl: 3600 }
    semantic: { enabled: false, threshold: 0.95, embedder: "openai:text-embedding-3-small" }   # (?) off until you choose

  guardrails:
    input:  [pii_redact, injection_scan]      # the Stage 5.2 guards, by name
    output: [secrets_scan]

  logging:
    store: postgres                           # spend and request metadata, always
    content: metadata                         # metadata | redacted | full  (default: no prompt text kept)
    sinks:
      - { type: otlp,   endpoint: "${OTLP_ENDPOINT}" }
      - { type: s3,     bucket: acme-llm-logs, prefix: proxy/, content: redacted }
      - { type: langfuse }                    # (?)

  prices: { refresh: daily }                  # uses the live-list layer already built in the SDK
```

---

## 4. Keys, budgets and model access

Apps and customers get **virtual keys**. They cannot reach a provider key, and each key can only do what you allow.

```bash
# the admin key creates keys; the printed key is shown once and stored hashed
orq proxy keys create --name support-bot \
    --models cheap,smart \
    --budget 50 --period month \
    --rpm 120 --max-concurrent 10 \
    --guardrails default \
    --tags team=support,env=prod
# -> orq-live-9f3...   (copy it now)

orq proxy keys list
orq proxy keys rotate support-bot        # new key, old one works for 24 hours (?)
orq proxy keys revoke support-bot
orq proxy spend --by key --month
```

Per customer in a SaaS (each customer is a virtual key, or one key plus a `user` tag):

```python
admin = oq.ProxyAdmin(url=PROXY_URL, admin_key=ADMIN_KEY)               # (?)
key = await admin.keys.create(
    name=f"customer-{customer.id}", models=["cheap"], budget_usd=5, period="month", rpm=30,
    tags={"customer": customer.id, "plan": "starter"},
)
# store key.secret in your own secret store; the customer's usage is now capped and billed to this key
```

---

## 5. A chatbot through the proxy

### With the Orqestra SDK (design: needs the Stage 1.3 `openai_compatible` provider)

```python
import orqestra as oq

llm = oq.LLM("proxy:cheap")                       # (?) reads ORQ_PROXY_URL and ORQ_PROXY_KEY
                                                  # same API as always: achat, streaming, tools, structured output

async def reply(history: list[oq.Message], user_id: str) -> str:
    r = await llm.achat(
        history,
        metadata={"user": user_id, "session": session_id},     # (?) tags land in spend and logs
        budget=oq.Budget(max_cost_usd=0.02),                   # the per-request cap still works here
    )
    return r.text
```

### With any OpenAI client (works with the proxy once built, from any language)

```python
from openai import OpenAI
client = OpenAI(base_url=os.environ["ORQ_PROXY_URL"], api_key=os.environ["ORQ_PROXY_KEY"])
r = client.chat.completions.create(model="cheap", messages=[{"role": "user", "content": "Hello"}])
```

```bash
curl $ORQ_PROXY_URL/chat/completions -H "Authorization: Bearer $ORQ_PROXY_KEY" \
     -H "Content-Type: application/json" -d '{"model":"cheap","messages":[{"role":"user","content":"Hi"}]}'
```

The answer carries Orqestra extras in headers and a documented block: `x-orq-model` (the model that really answered), `x-orq-cost-usd`, `x-orq-cache: hit|miss`, `x-orq-trace-id`.

Today (before the proxy exists) the same shape works against any OpenAI-compatible server by giving the OpenAI-style provider a `base_url`; the proxy is that server.

---

## 6. An agent through the proxy

The agent does not know a proxy exists. Only the model changes.

```python
import orqestra as oq

@oq.tool
async def order_status(order_id: str) -> str:
    """Look up an order."""
    return await shop.status(order_id)

agent = oq.Agent(                                           # (Stage 3, not built yet)
    name="support",
    model=oq.LLM("proxy:smart"),                            # one alias; the proxy picks, retries and falls back
    instructions="Help customers with their orders. Be brief.",
    tools=[order_status],
    budget=oq.Budget(max_cost_usd=0.10, max_llm_calls=8),   # per run, in the SDK
)
result = await agent.ainvoke("Where is order 1234?", user_id=user.id)
```

Two budgets then apply, and the smaller one stops the run: the run's `Budget` in your code, and the key's monthly budget in the proxy. A run stopped by the key's budget ends with a clear `BudgetExceededError` (HTTP 402 (?) from the proxy), not a mystery 500.

---

## 7. Caching, limits, guardrails: what the caller sees

| Event | What happens | What your code gets |
|---|---|---|
| Same request again (exact cache on) | Answer served from Redis, no provider call, cost 0 | The same response, `x-orq-cache: hit` |
| Provider returns 429 | Retry with `Retry-After`, then the next model in the alias | A normal answer, `x-orq-model` shows the fallback |
| Your key goes over its `rpm` | The request is refused before any provider call | HTTP 429 with `Retry-After`; `RateLimitError` in the SDK |
| Key asks for a model it may not use | Refused | HTTP 403, `ModelNotAllowedError` (?) |
| Key budget used up | Refused | HTTP 402 (?), `BudgetExceededError` |
| Input guardrail blocks (e.g. an injection) | The provider is never called | HTTP 400 with the guardrail name and reason |
| Output guardrail blocks or redacts | Blocked or redacted answer | The reason, or the redacted text, with `x-orq-guardrail` |
| All models in the alias fail | Error after the fallback chain | `AllModelsFailedError` with each attempt listed |

Caching rules: a response is cached only for an identical request; never when the key's tags or tenant differ; never when the request has tools whose result changes the answer (`cache: auto` (?) decides, `cache: off` per request overrides); semantic cache is off by default because it can return a wrong neighbour. Hits are counted, and the saved cost is shown in spend.

---

## 8. Prompts, batches and pass-through

```python
# Versioned prompts: change the text in the console, not in code. (Stage 5.3 + proxy)
r = await llm.achat([oq.prompt_ref("support-reply", label="production", vars={"customer": name})])   # (?)
# or from any client:  model="cheap",  messages=[{"role": "user", "content": "prompt:support-reply@production"}]  (?)

# Batches: cheaper, slower, for big jobs (uses the provider's batch API where there is one)
batch = await llm.batches.create(requests=jobs, completion_window="24h")                              # (?)
await batch.wait()
results = await batch.results()
```

```bash
# Pass-through: a provider's own API, with the same key check, limits, spend and logs
curl $ORQ_PROXY_URL/pass/anthropic/v1/messages -H "Authorization: Bearer $ORQ_PROXY_KEY" ...         # (?) path
```

Pass-through is for what the common format cannot express (a provider's own file or fine-tuning endpoint). It forwards only to hosts on an allow list.

---

## 9. Seeing what happened

Every proxy request is a span in the same trace format as the SDK, so one trace can show your agent's run **and** the proxy's attempts under it (cache check, guardrail, each model attempt, cost). `orq ui` shows both. In the console:

- **Spend:** by key, customer tag, alias, model and day; unknown prices are flagged, never counted as zero.
- **Requests:** status, latency, tokens, cost, which model answered, cache hit, guardrail decision, a link to the trace.
- **Alerts:** error rate, latency and spend per key (a key at 80% of its budget).

---

## 10. A production project layout

```
acme-support/
  docker-compose.yml        # app, orq-proxy, postgres, redis
  proxy.yml                 # aliases, limits, cache, guardrails, logging
  .env                      # provider keys + admin key (not in git)
  app/
    main.py                 # FastAPI: one LLM / Agent object per process, created at startup
    agents.py               # oq.Agent(model=oq.LLM("proxy:smart"), ...)
    tools.py                # @oq.tool functions
  tests/
    test_agent.py           # runs with the fake provider, no proxy and no network
  ops/
    create_keys.sh          # orq proxy keys create ...
```

Rules that keep it safe and cheap:

1. **Apps hold a virtual key only.** Provider keys exist in the proxy's environment and nowhere else.
2. **One key per app, or per customer when each must be capped.** Never share the admin key.
3. **Always set a budget and an `rpm` on every key.** A runaway loop stops at the key, not on your bill.
4. **Use aliases, never provider model names, in app code.** Changing a model is a `proxy.yml` change and a restart, not a deploy of every app.
5. **Keep the SDK's per-run `Budget` as well.** The proxy caps the key; the `Budget` caps one run.
6. **Tests use `oq.LLM("fake:...")`** (built), so they never call the proxy or a provider.
7. **Log metadata by default.** Turn on `redacted` or `full` content logging only per key, with a reason, because prompts contain customer data.
8. **Run two proxy containers behind a load balancer once traffic matters.** Redis keeps their limits, health and cache shared.

---

## 11. SDK direct or through the proxy

| Situation | Use |
|---|---|
| Script, notebook, one app, local development | SDK direct: `oq.LLM("openai:gpt-4o")` |
| Several apps or languages, one place for keys | Proxy |
| Per-customer or per-team limits and budgets | Proxy |
| One log, spend and guardrail policy for everything | Proxy |
| Lowest possible latency, single app, you own the keys | SDK direct (the proxy adds one network hop) |

If the proxy is down, an app configured with a fallback can still call a provider directly: `oq.LLM(models=["proxy:smart", "openai:gpt-4o-mini"])` (the second needs its own key in that app, so keep this for apps you fully trust).

---

## 12. What is built and what is not

| Item | Status |
|---|---|
| `LLM`, routing, retry with `Retry-After`, fallback, health cooldown, `Budget`, prices and cost per call, `llm.yml`, live price refresh | **Built** |
| Pointing the OpenAI-style provider at another server with `base_url` | **Built** |
| `proxy:` provider (`openai_compatible`) | Designed (Stage 1.3) |
| Own-traffic `RateLimiter` and `ConcurrencyLimiter`, shared-state interfaces | Designed (hardening gate) |
| Response cache | Designed (Stage 3 list) |
| Guardrails, tracing, versioned prompts | Designed (Stages 5.1 to 5.3) |
| Server, aliases, virtual keys, spend store, budgets per key, batches, pass-through, object-store logging, console pages, Docker image | Designed (Stage 10.0) |
| All names marked `(?)` | Not final |
