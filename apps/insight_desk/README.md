# Insight Desk

Ask a question about African countries. Three agents answer it from real development data, compute the numbers in a
sandbox, and write a brief. Every number in the brief is checked against the data. Nothing is published until a
person approves it.

Built with [Orqestra](../../README.md): agents, tools, a code sandbox, approvals that survive a restart, and stored traces.

## What happens when you ask

```
editor (plans, writes the brief, asks to publish)
├── data_scout   picks indicators, downloads them for your countries and years  → data/<indicator>.csv
└── analyst      lists the files, writes Python, runs it in Docker               → growth, gaps, rankings
then: publish_brief  ── waits for a person ──►  approved: published, run ends
                                                 declined: not published; the desk answers with the brief
```

- **Real data.** The data comes from [Our World in Data](https://ourworldindata.org) charts (World Bank, ITU, UN and
  WHO series) as plain CSV. It is downloaded once and reused. If the connection fails, the last saved copy is used and
  labelled as such.
- **Computed, not guessed.** The analyst runs its own Python in a Docker sandbox: no network, a read-only system,
  not root, and memory and time limits. The data files are placed next to the program.
- **Checked.** Each finding names a country, indicator, year and value, and the desk looks that value up in the
  saved file. "✓ in the data", "✗ differs" (with the real value) or "? not in the data".
- **Approved.** Publishing needs a person. The run is saved to SQLite while it waits, so the app can be closed and the
  decision made days later, in another process.
- **Traced.** Every agent, model call and tool call is stored with time, tokens and cost (Traces tab, or
  `orqestra ui --open`: traces go to the store every Orqestra app shares, `~/.orqestra/orqestra.db`, under the project `insight-desk`).
- **Budgeted.** One money limit covers the whole team for each question (default $0.30; the live runs below cost
  under one US cent each).

## Run it

From the repository root, with the SDK's environment:

```bash
pip install -r apps/insight_desk/requirements.txt     # streamlit, pandas, python-dotenv
streamlit run apps/insight_desk/app.py
```

Or in the terminal, with the live console view:

```bash
python apps/insight_desk/run.py "How has access to electricity changed?" --countries NGA KEN ETH GHA --years 2010 2023
python apps/insight_desk/run.py --pending                     # runs waiting for a decision
python apps/insight_desk/run.py --decide q-1a2b3c --approve   # decide later, from another process
```

It needs:
- a model key (`OPENAI_API_KEY` for the default `openai:gpt-4o-mini`), from `src/.env` or the environment;
- Docker for the sandbox. Pull `python:3.12-slim` once, or pass any local image with Python
  (`--image ... --python python3`). `--sandbox subprocess` runs the code without isolation: use it only on a machine
  you trust.

Everything is kept in `~/.insight-desk`: `runs.db` (saved runs), `cache/` (downloaded data), `runs/<id>/`
(each question's files) and `published/`.

## Tests

```bash
python -m pytest apps/insight_desk/tests
```

These run offline, with a scripted model, a fake data server and the subprocess sandbox. They cover:
- the full run, paused for approval;
- a fresh process approving it, with the brief published exactly once;
- the fact check catching a wrong number;
- the stored trace tree;
- a declined brief;
- no connection (the saved copy is used and labelled);
- country names, run-id safety and the live timeline.

## Checked live (2026-12-18, openai:gpt-4o-mini, Docker)

| Question | Model calls | Cost | Numbers checked |
|---|---|---|---|
| Electricity access, NGA/KEN/ETH/GHA, 2010-2023 (paused, approved later from a new process) | 21 + 2 | $0.0094 | 4 of 4 match |
| Mobile subscriptions vs internet use, NGA/KEN/GHA/ETH/ZAF, 2010-2023 | 9 | $0.0031 | 6 of 6 match |

The first run found three SDK gaps, all fixed since:
- the analyst guessed a file name (it now lists the files first);
- an approval showed arguments that could not run (they are now checked before anyone is asked);
- an approved final tool asked the model again (it now ends the run).

Not yet checked: the Streamlit UI in a browser, other model providers, and a decision taken days later.
