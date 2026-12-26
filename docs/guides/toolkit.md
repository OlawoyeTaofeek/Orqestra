# The toolkit: ready-made tools

`oq.toolkit` gives an agent tools it can use straight away: web search, reading pages, Wikipedia in any language,
arXiv papers, files in one folder, questions about JSON and CSV files, the time, arithmetic, calls to HTTP APIs you
allow, asking a person, speech to text, a typed final answer, and whole services as bundles (Tavily, Exa, Firecrawl).
`oq.hosted` declares the model provider's own tools (its web search, code execution, file search).

```python
import orqestra as oq

agent = oq.Agent(
    "openai:gpt-4o-mini",
    instructions="Search, read a source page, then answer in two sentences and name your sources.",
    tools=[oq.toolkit.web_search, oq.toolkit.read_page, oq.toolkit.current_time(timezone="Africa/Lagos")],
    max_cost_usd=0.05,                           # model calls and paid searches together
)

result = agent.run("What is the Central Bank of Nigeria's current policy rate?")
print(result.text)
print([c.url for c in result.citations])        # every source the tools found or read
print(result.cost_usd)                           # includes the searches
```

Every tool follows the same rules as one you write: typed arguments, a timeout, a size limit on results, side effects
declared. What they fetch from outside is shown to the model as untrusted data, and its addresses become the run's
`citations`. A paid service reserves its price on the run's budget before it is called, so a run that cannot afford a
search stops before spending.

Tools with options are ready as they are, and can be called to make a configured copy:

```python
oq.toolkit.web_search                               # defaults
oq.toolkit.web_search(backend="tavily", max_results=3)
oq.toolkit.wikipedia(language="sw")
```

## What is in it

| Tool | What it does | Key | Changes things |
|---|---|---|---|
| `web_search` | Searches the web; typed `SearchHit` results (title, url, snippet, published, source) | see below | no |
| `read_page` | Reads a page as Markdown (HTML, text, JSON; PDF with `pip install pypdf`), in parts for long pages | none (or a service) | no |
| `wikipedia` | Searches Wikipedia in any language (`en`, `sw`, `yo`, `ha`, `ig`, `zu`, `am`, `fr`, `ar`, ...) and returns summaries | none | no |
| `arxiv` | Searches papers; typed `Paper` results (id, title, authors, year, abstract, url, pdf url) | none | no |
| `current_time` | The date and time in a time zone | none | no |
| `calculator` | Arithmetic without `eval`: `+ - * / // % **`, brackets, `sqrt`, `log`, `round` ... | none | no |
| `json_query(folder=...)` | Path expressions over a JSON file: `orders[?status == 'paid'].total` | none | no |
| `csv_query(folder=...)` | Filters, groups and adds up a CSV file's rows (`"12,500"` and `"₦4000"` read as numbers) | none | no |
| `http_request(allow=[...])` | Calls HTTP APIs on the hosts you list; anything but GET needs a person's approval | yours | maybe |
| `files(folder=..., mode=...)` | `read_file`, `list_dir`, `glob`, `grep`; with `mode="write"` also `write_file`, `edit_file` (each also alone: `read_file(folder=...)`) | none | when writing |
| `ask_user` | Asks the person a question and waits (the terminal, or your channel: `ask_user(ask=...)`) | none | no |
| `transcribe(model=..., folder=...)` | Speech to text for audio files (voice notes, meetings); Whisper on Hugging Face by default | `HF_TOKEN` | no |
| `finish(output_type=...)` | Ends a run with a validated answer of your type (`result.output` is that type) | none | no |
| `tavily()`, `exa()`, `firecrawl()` | Every capability of one service, as separate tools (see "Service bundles") | the service's | no |

`oq.toolkit.all_safe()` returns every tool in the table that changes nothing and needs no key or approval.

## Web search

```python
oq.toolkit.web_search                              # "auto": the first of Tavily, Exa, Brave, Firecrawl with a key, else DuckDuckGo
oq.toolkit.web_search(backend="tavily")            # TAVILY_API_KEY
oq.toolkit.web_search(backend="exa")               # EXA_API_KEY: results carry each page's best passages
oq.toolkit.web_search(backend="brave")             # BRAVE_API_KEY: Brave's own index
oq.toolkit.web_search(backend="firecrawl")         # FIRECRAWL_API_KEY
oq.toolkit.web_search(backend="searxng", base_url="http://localhost:8888")   # your own SearXNG: no key, no cost
oq.toolkit.web_search(backend="duckduckgo")        # no key, no cost, often refuses automated use
oq.toolkit.web_search(backend=MySearch())          # your own: name, cost_per_search, async search(http, query, n)
```

Prices checked 2026-12-18 and used to reserve each search on the budget: Tavily $0.008 a basic search
([credits](https://docs.tavily.com/documentation/api-credits)); Exa $0.007 for up to 10 results plus passages
([pricing](https://exa.ai/pricing)); Brave $0.005 ([pricing](https://api-dashboard.search.brave.com/documentation/pricing));
Firecrawl 2 credits per 10 results ([pricing](https://www.firecrawl.dev/pricing)). Where the service reports what a
call cost (Exa, Firecrawl, Tavily's credits), that is what is charged.

- **Tavily** is built for agents. A search is sent as a basic search (1 credit); its price is $0.008 a credit
  pay-as-you-go ([Tavily credits](https://docs.tavily.com/documentation/api-credits), checked 2026-12-18). Pass
  `cost_per_search=` if your plan is cheaper. Each search is reserved on the run's budget before it is sent.
- **DuckDuckGo** has no search API. Its results page refuses automated readers on many networks: when this was written
  it answered every request with a bot check. The toolkit does not pretend to be a browser to get past that. When it
  refuses, the error tells the model and you to set `TAVILY_API_KEY`.
- A missing key fails when the tool is configured, naming the variable: `TAVILY_API_KEY is not set (backend="tavily")`.

## Keys: argument, `llm.yml`, environment, or per user

A key is looked for in this order: the `api_key=` argument, then `llm.yml`, then the environment variable.

```yaml
# llm.yml (keys must be ${VARIABLE} references; a plain key in the file is refused)
toolkit:
  web_search: {backend: tavily, max_results: 5}
  tavily: {api_key: "${TAVILY_API_KEY}", only: [search, extract]}
  firecrawl: {api_key: "${FIRECRAWL_API_KEY}", approve: [crawl]}
```

Options not given in code come from the file; code wins. When each of your customers brings their own key, give the
key to each run instead:

```python
tools = [oq.toolkit.web_search(backend="tavily", api_key=oq.toolkit.PER_USER)]
context = oq.RunContext(secrets=lambda name: vault.get(customer_id, name))      # may be async
result = agent.run("...", context=context)
```

A key from the run is used before the configured one. Keys never appear in `repr`, events or what the model sees.

## Service bundles

A bundle is everything one service offers, as separate tools sharing one key:

```python
oq.toolkit.tavily()        # tavily_search, tavily_extract (up to 20 pages), tavily_crawl (a site), tavily_map (a site's addresses)
oq.toolkit.exa()           # exa_search, exa_contents, exa_answer (a cited answer)
oq.toolkit.firecrawl()     # firecrawl_scrape (JavaScript pages), firecrawl_crawl, firecrawl_map, firecrawl_search, firecrawl_extract

oq.toolkit.tavily(only=["search", "extract"])     # pick capabilities
oq.toolkit.firecrawl(approve=["crawl"])           # a person approves each crawl, seeing its real arguments
oq.toolkit.exa(prefix=False)                      # plain names: search, contents, answer
```

A bundle goes straight into `tools=[...]`. Two tools with one name fail when the agent is built, naming both. Every
call reserves its price first (a crawl of 50 pages the run cannot afford is never sent) and records what the service
says it charged. Two capabilities differ from older plans: Exa has deprecated `findSimilar` ("prefer /search with a
query describing the source"), so there is no `exa_find_similar`; Firecrawl removed `/extract` on 2026-12-17, so
`firecrawl_extract` uses its replacement, a scrape with a JSON format (5 credits a page).

## Hosted tools: the provider's own

```python
tools=[oq.hosted.web_search(fallback=oq.toolkit.web_search)]
tools=[oq.hosted.web_search(fallback=oq.toolkit.web_search, providers=["openai", "anthropic"])]
tools=[oq.hosted.code_execution(), oq.hosted.file_search(vector_store_ids=["vs_..."])]
```

| | OpenAI (Responses) | Anthropic | Gemini |
|---|---|---|---|
| `web_search` | `web_search`, $10 / 1k calls | `web_search_20250305`, $10 / 1k | Google Search grounding, $14 / 1k queries after 5,000 free a month |
| `code_execution` | `code_interpreter` | `code_execution_20250825` | code execution |
| `file_search` | `file_search` (your vector stores) | none | none |

The provider runs the tool; its sources become `result.citations`, and its searches are counted in each response's
usage (`usage.provider_data["hosted_tool_calls"]`) and added to the cost when the model's price is known. Where the
provider has none (Groq, Together, a local model), the `fallback` runs; with no fallback the agent refuses before
calling the model. `providers=` keeps the hosted tool to the providers you name: Gemini's grounding is not on its free
tier, and a free-tier key gets HTTP 429 for it. Checked live 2026-12-18: OpenAI (3 searches, cited cbn.gov.ng);
Together used the fallback. Not checked live: Anthropic (no working key here) and Gemini grounding (free-tier key).

## Reading pages safely

- **Public addresses only.** A model can be talked into fetching `http://169.254.169.254/` (cloud credentials) or
  `http://localhost:8080/admin`. `read_page` resolves the host first and refuses private, loopback, link-local and
  reserved addresses, and checks every redirect again. `read_page(allow_private=True)` is for your own intranet.
  Known limit: a DNS server that answers differently on the second lookup (DNS rebinding) is not stopped here, so run
  browsing agents where they cannot reach internal services.
- **Size limits.** At most `max_bytes` (5 MB) is downloaded; the model gets `max_chars` (12,000) at a time and can ask
  for the next part with `start`.
- **robots.txt is respected** (`respect_robots=False` for sites you own).
- **PDFs** are read when `pypdf` is installed; `read_page(allow_pdf=False)` refuses them.
- **Pages that need JavaScript**: `read_page(backend="firecrawl")` or `backend="tavily"` reads through that service
  (paid, charged to the run).
- **Untrusted content.** The page is wrapped in `<untrusted_content source="...">` markers with a note that it is data,
  not instructions, and a page cannot close the markers itself. Say the same in your instructions.

## JSON and CSV questions

```python
tools=[oq.toolkit.csv_query(folder="./data"), oq.toolkit.json_query(folder="./data")]
```

`csv_query(path, columns, where, group_by, aggregate, order_by, limit)`: called with only the path it shows the columns
and first rows; `where=["city = Lagos", "amount > 1000"]`, `group_by="city"`, `aggregate=["sum:amount", "count"]`,
`order_by="-sum_amount"`. `json_query(path, query)`: `a.b`, `a[0]`, `a[-1]`, `a[*].b`, `a[?b == 'x']`, `a[?n > 5].id`,
`a[?name contains 'ade']`. Both stay in their folder and cap what they return, so a large file never floods the model.

## Asking a person, and speech to text

```python
tools=[oq.toolkit.ask_user]                                   # on this terminal
tools=[oq.toolkit.ask_user(ask=send_and_wait_for_reply)]      # your channel: (question, options) -> answer, sync or async
tools=[oq.toolkit.transcribe(folder="./voice-notes")]         # mp3, wav, m4a, ogg/opus (WhatsApp), flac, webm
```

`ask_user` waits inside the run, in this process (up to 10 minutes by default). A run that pauses for days and resumes
after a restart needs durable runs (Stage 4). With no `ask=` and no terminal, the model is told no one can be asked.

## Files in one folder

```python
tools=[*oq.toolkit.files(folder="./data")]                   # read_file, list_dir, glob, grep
tools=[*oq.toolkit.files(folder="./out", mode="write")]      # also write_file, edit_file
```

Every path is resolved (`..`, absolute paths and links included) and must stay inside the folder. `write_file` never
replaces a file unless `overwrite=True`; `edit_file` replaces one exact, unique piece of text. Writing tools are side
effects: they are not retried, and `oq.tools.ReadOnly()` blocks them. `files(..., needs_approval=True)` asks a person
before each write.

## Your own tools: sources, trust and cost

The toolkit uses nothing you cannot use. Return `oq.tools.ToolOutput` to report sources and mark fetched content, and
wrap a paid call in `oq.tools.paid`:

```python
@oq.tool
async def company_news(ctx: oq.ToolContext, company: str) -> oq.tools.ToolOutput:
    """Recent news about a company."""
    async with oq.tools.paid(ctx, 0.002, label="news search"):     # refused before sending if the budget is short
        articles = await news_api.search(company)

    return oq.tools.ToolOutput(
        [a.summary for a in articles],
        sources=[oq.messages.Citation(title=a.title, url=a.url) for a in articles],
        untrusted=True,
    )
```

If HTTPS in your own tools fails with `CERTIFICATE_VERIFY_FAILED` (an antivirus or a company network inspects HTTPS),
use `httpx.AsyncClient(verify=oq.tools.system_trust())`.

## Testing without a network

```python
from orqestra.toolkit import SearchHit
from orqestra.toolkit.testing import FakeSearch, offline, search

fixed = search([SearchHit(title="CBN circular", url="https://cbn.gov.ng/x")])     # the same hits for every query
by_query = FakeSearch({"jollof": [SearchHit(title="Jollof rice", url="https://en.wikipedia.org/wiki/Jollof_rice")]})
agent = oq.Agent(llm, tools=[oq.toolkit.web_search(backend=by_query), oq.toolkit.read_page])


def site(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, html="<main><h1>Jollof</h1><p>A West African rice dish.</p></main>")


with offline(site):                   # every toolkit request goes to site(); host names resolve without DNS
    result = agent.run("Where is jollof from?")

assert by_query.queries == ["jollof"]
```

`offline(handler, addresses={"intranet.example": "10.0.0.5"})` maps a name to an address, to test that private
addresses are refused.

## Using a tool yourself

Every toolkit tool is an ordinary tool: `await oq.toolkit.wikipedia.ainvoke({"query": "Lagos"})`, `invoke_sync(...)` in
a script, or in `oq.tools.ToolExecutor([...])` with your own loop (paid calls still charge the context's budget).

## Running code: `run_python`

```python
tools=[oq.toolkit.run_python(files="data/", output_folder="out/")]           # Docker, python:3.12-slim
tools=[oq.toolkit.run_python(image="my/python-image", python="python3", timeout=20, memory_mb=256)]
```

The model writes a program, and it runs in a fresh Docker container each time:
- no network;
- a read-only system and not root;
- every capability dropped;
- limits on memory, CPU, processes and time (exit code 142 means it was stopped).

The files you give are placed next to the program. `files=` takes a dict, or a folder that is read again before every
run. Files the program creates are copied to `output_folder`. The model gets back the exit code, `stdout`, `stderr` and
the files it made. `backend="auto"` (the default) never falls back to an unisolated run. `backend="subprocess"` runs
on your machine without isolation, so use it only for code you would run yourself. Checked live with Docker
(2026-12-18): no network, user 65534, a 128 MB cap enforced and a 3-second limit stopping at 4.7 s.

`web_search` with no key: DuckDuckGo refuses automated use on many networks (a bot check, HTTP 202). `auto` then tries
Wikipedia's search API. If that refuses too (it answered HTTP 403 to every Python HTTP client from the network where
this was written, 2026-12-18), the error says what to set: `TAVILY_API_KEY`, or `SEARXNG_URL` for your own SearXNG
server.

## Not built yet

`bash`, `ask_user` that survives a restart, the planning preset with `write_todos` and a virtual filesystem (`oq.agents.deep`), Semantic Scholar, PubMed and
Crossref, more bundles (Brave, Serper, Jina Reader), and a cost line for OpenAI's code interpreter sessions.
