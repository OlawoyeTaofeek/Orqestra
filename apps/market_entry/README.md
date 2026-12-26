# Market Entry Desk

A multi-agent application built on Orqestra. Tell it what your business does and which African markets you are weighing. A team of eight agents researches the markets: live web search, real indicator data, and code it runs in a sandbox. It then writes a market-entry memo with every number checked against the data, and asks you before publishing. Every step is traced, with prompts, replies, tool calls, cost and timing, and you can watch it in Orqestra's own trace UI.

```
lead                        plans, delegates, writes the memo, has it reviewed, asks to publish it
├── macro_analyst           sizes and compares the markets with numbers
│   ├── data_scout          downloads Our World in Data indicators
│   └── quant               computes growth, gaps and rankings in a Python sandbox
├── regulation_researcher   licences, regulators, data and consumer rules (web)
├── competition_researcher  who serves the market today, pricing, recent moves (web)
├── risk_reviewer           checks the draft against the evidence, on another provider
└── localizer               writes the summary in the market's language
```

## What it shows Orqestra doing

| Need | How |
|---|---|
| Several providers in one run | Lead on OpenAI with Anthropic as fallback; workers on OpenAI with Gemini as fallback; reviewer on Anthropic first. One shared event bus, one trace. |
| Agents calling agents | `agent.as_tool()`, nested two levels (lead, then macro_analyst, then data_scout and quant). |
| Real tools | Tavily web search, page reading, Our World in Data downloads (cached for offline use), `run_python` in Docker. |
| Typed results | The memo is a Pydantic `Memo`; the reviewer returns a typed `Review`. |
| A person decides | `publish_memo` needs approval and ends the run. The run is saved, so you can approve days later from another process. |
| Spending limit | One `max_cost_usd` covers the whole team, including paid search. |
| Personal data | An input guardrail removes phone numbers and emails before any model sees the request (NDPA, Kenya DPA). |
| Checked numbers | Every number in the memo is compared with the downloaded data; the published memo says which match. |
| Tracing | Every model call is stored with its full messages, tools offered and reply (keys masked), plus tool arguments and results, approvals, guardrails, cost and timing. |

## Run it

From the repository root, with Orqestra installed (`pip install -e .`):

```bash
# keys: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, TAVILY_API_KEY (environment or .env)
cd apps/market_entry
python run.py "A Lagos fintech that gives small shops a mobile app and USSD to collect payments and get loans" \
    --markets KEN GHA --language Swahili --ui
```

`--ui` serves the trace UI at http://127.0.0.1:7860 while the team works. The run pauses before publishing:

```bash
python run.py --pending
python run.py --decide m-1a2b3c4d5e --approve      # or --decline
```

To browse the traces later: `orqestra ui --open`. Traces go to the store every Orqestra app shares (`~/.orqestra/orqestra.db`, project `market-entry-desk`), so the UI shows this desk next to Insight Desk.

The code sandbox uses Docker by default (`--image python:3.12-slim`; pull it once). `--sandbox subprocess` runs the code without isolation; use it only on your own machine.

## Files

| File | What it holds |
|---|---|
| `market_entry/team.py` | The eight agents, their tools, and `ask` / `decide` |
| `market_entry/models.py` | `Memo`, `Review`, the number checks and the Markdown output |
| `market_entry/guards.py` | Contact-detail redaction and the uncited-memo warning |
| `market_entry/data.py`, `catalog.py` | Our World in Data downloads, the indicators and the 54 countries |
| `run.py` | The terminal runner with live progress and the trace UI |
| `tests/` | The whole team offline: scripted models, fake search and downloads, real Python and real traces |

## Limits

- Web research is only as good as what search finds. Researchers must cite URLs, and the reviewer flags unsupported claims, but nothing confirms that a page says what the extract suggests.
- Indicator data ends where Our World in Data's series end (often two to three years before today).
- Costs depend on the models and how much the researchers read. One question has cost well under $0.75, the default limit.
