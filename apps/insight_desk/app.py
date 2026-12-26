"""Insight Desk: ask a question about African countries, watch three agents answer it from real data, approve the brief.

    streamlit run apps/insight_desk/app.py

Needs a model key (OPENAI_API_KEY for the default; read from src/.env or the environment) and Docker for the code
sandbox (or choose "subprocess" in the sidebar, on a machine you trust).
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / "src" / ".env")

from insight_desk import Brief, Check, Desk, DeskConfig, Outcome, draft_of
from insight_desk.catalog import COUNTRIES, INDICATORS
from insight_desk.data import read_saved
from insight_desk.desk import PROJECT
from insight_desk.live import Line, describe
from insight_desk.models import check

import orqestra as oq
from orqestra.toolkit import docker_available

st.set_page_config(page_title="Insight Desk", page_icon="🌍", layout="wide")

st.markdown(
    """
<style>
  .block-container { padding-top: 1.6rem; max-width: 1250px; }
  .hero { background: linear-gradient(120deg, #0f5132 0%, #146c43 45%, #c58a1b 100%); color: #fff; border-radius: 18px;
          padding: 1.4rem 1.8rem; margin-bottom: 1.2rem; box-shadow: 0 6px 24px rgba(15,81,50,.18); }
  .hero h1 { color: #fff; margin: 0; font-size: 2.0rem; letter-spacing: -.5px; }
  .hero p { margin: .35rem 0 0 0; opacity: .92; font-size: 1.02rem; }
  .pill { display: inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .78rem; font-weight: 600;
          margin-right: .35rem; }
  .ok { background: #d1f2df; color: #0f5132; } .bad { background: #fbd9d9; color: #842029; }
  .warn { background: #fff0c2; color: #7a5a00; } .info { background: #dbe8ff; color: #0b3c8c; }
  .card { border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: .8rem;
          background: rgba(250,250,250,.03); }
  .finding { padding: .55rem .2rem; border-bottom: 1px dashed rgba(128,128,128,.25); }
  .line { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .86rem; padding: .12rem 0; }
  .muted { opacity: .7; font-size: .84rem; }
  .span { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .85rem; padding: .18rem 0; }
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = [
    "How has access to electricity changed, and who improved fastest?",
    "Which countries grew mobile phone subscriptions the most since 2010?",
    "How do child mortality and life expectancy compare, and what changed in the last decade?",
    "Is extreme poverty falling, and where is it falling fastest?",
    "How fast is internet use growing compared with mobile subscriptions?",
]


# ============================================================================
# SETTINGS AND THE DESK
# ============================================================================


def sidebar() -> DeskConfig:
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        keys = {"OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY", "Gemini": "GEMINI_API_KEY", "Together": "TOGETHER_API_KEY"}
        present = [name for name, var in keys.items() if os.environ.get(var)]
        models = ["openai:gpt-4o-mini", "openai:gpt-4.1-mini", "anthropic:claude-haiku-5-5", "gemini:gemini-3.5-flash-lite"]
        model = st.selectbox("Model", models, help="provider:model. The key is read from src/.env or the environment.")
        st.caption("Keys found: " + (", ".join(present) if present else "none"))
        budget = st.slider("Money limit per question (USD)", 0.05, 1.00, 0.30, 0.05)
        st.markdown("### 🧪 Code sandbox")
        docker = docker_available()
        sandbox = st.radio("Run the analyst's code in", ["docker", "subprocess"], index=0 if docker else 1, horizontal=True,
                           help="Docker: no network, read-only, non-root, memory and time limits. Subprocess: not isolated.")
        image = st.text_input("Docker image", os.environ.get("INSIGHT_IMAGE", "python:3.12-slim"))
        python = st.text_input("Python in the image", os.environ.get("INSIGHT_PYTHON", "python"))
        st.caption(("🟢 Docker is running" if docker else "🔴 Docker is not running") + " · standard library is enough")
        home = Path(st.text_input("Data folder", str(Path.home() / ".insight-desk")))
        st.markdown("---")
        st.caption("Built with Orqestra: agents, tools, a sandbox, durable approvals and stored traces.")

    return DeskConfig(home=home, model=model, sandbox=sandbox, image=image, python=python, budget_usd=budget)  # type: ignore[arg-type]


@st.cache_resource(show_spinner=False)
def open_desk(home: str, model: str, sandbox: str, image: str, python: str, budget: float) -> Desk:
    return Desk(DeskConfig(home=Path(home), model=model, sandbox=sandbox, image=image, python=python, budget_usd=budget))  # type: ignore[arg-type]


# ============================================================================
# SHOWING A BRIEF
# ============================================================================

MARKS = {"matches": ("ok", "✓ in the data"), "differs": ("bad", "✗ differs from the data"), "no data": ("warn", "? not in the data")}


def show_brief(brief: Brief, checks: list[Check], data_folder: Path) -> None:
    agree = sum(c.status == "matches" for c in checks)
    st.markdown(f"#### {brief.title}")
    st.markdown(brief.summary)
    a, b, c = st.columns(3)
    a.metric("Findings", len(brief.findings))
    b.metric("Numbers checked against the data", f"{agree} / {len(checks)}")
    c.metric("Indicators", len({f.indicator for f in brief.findings}))

    for item in checks:
        css, label = MARKS[item.status]
        finding = item.finding
        actual = f" · data says {item.actual:g}" if item.status == "differs" and item.actual is not None else ""
        name = COUNTRIES.get(finding.country.upper(), finding.country)
        st.markdown(
            f"<div class='finding'>{finding.statement}<br><span class='pill {css}'>{label}</span>"
            f"<span class='muted'>{name} · {finding.indicator} · {finding.year}: {finding.value:g}{actual}</span></div>",
            unsafe_allow_html=True,
        )

    charts = [c for c in dict.fromkeys([*brief.charts, *(f.indicator for f in brief.findings)]) if (data_folder / f"{c}.csv").is_file()][:3]

    if charts:
        tabs = st.tabs([INDICATORS[c].title if c in INDICATORS else c for c in charts])

        for tab, indicator in zip(tabs, charts, strict=True):
            with tab:
                points = read_saved(data_folder / f"{indicator}.csv")
                frame = pd.DataFrame([{"year": p.year, "country": p.country, "value": p.value} for p in points])

                if not frame.empty:
                    table = frame.pivot_table(index="year", columns="country", values="value")
                    st.line_chart(table, height=300)
                    unit = INDICATORS[indicator].unit if indicator in INDICATORS else ""
                    st.caption(f"{unit} · source: Our World in Data (data from the World Bank and others)")

    with st.expander("Method and caveats"):
        st.markdown(f"**Method.** {brief.method}")

        for caveat in brief.caveats:
            st.markdown(f"- {caveat}")


def timeline(lines: list[Line]) -> str:
    colours = {"error": "#c0392b", "wait": "#b7791f", "done": "#2f855a", "tool": "#2b6cb0", "info": "inherit"}
    rows = []

    for line in lines[-60:]:
        detail = f" <span class='muted'>{_escape(line.detail)}</span>" if line.detail else ""
        rows.append(f"<div class='line' style='color:{colours[line.kind]}'>{line.icon} <b>{line.agent}</b> {_escape(line.text)}{detail}</div>")

    return "".join(rows)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run_live(work: Any, label: str) -> Outcome | None:
    """Run ``work(on_event)`` in a thread and draw its events as they come."""
    events: queue.Queue[Line] = queue.Queue()
    box: dict[str, Any] = {}

    def on_event(event: oq.core.events.Event) -> None:
        line = describe(event)

        if line is not None:
            events.put(line)

    def target() -> None:
        try:
            box["outcome"] = work(on_event)
        except Exception as exc:  # noqa: BLE001 - shown to the person
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    lines: list[Line] = []

    with st.status(label, expanded=True) as status:
        board = st.empty()
        thread.start()

        while thread.is_alive() or not events.empty():
            while not events.empty():
                lines.append(events.get())

            board.markdown(timeline(lines), unsafe_allow_html=True)
            time.sleep(0.25)

        if "error" in box:
            status.update(label=f"Failed: {type(box['error']).__name__}", state="error")
            st.error(str(box["error"]))
            return None

        outcome: Outcome = box["outcome"]
        cost = f"${outcome.cost_usd:.4f}" if outcome.cost_usd is not None else "cost unknown"
        done = "Waiting for your approval" if outcome.status == "paused" else "Done"
        status.update(label=f"{done} · {cost}", state="complete", expanded=outcome.status != "completed")

    return outcome


# ============================================================================
# PAGES
# ============================================================================


def ask_page(desk: Desk) -> None:
    left, right = st.columns([3, 2])

    with left:
        example = st.selectbox("Try a question", ["(write your own)", *EXAMPLES])
        question = st.text_area("Your question", value="" if example == "(write your own)" else example, height=90,
                                placeholder="e.g. Which countries improved access to clean cooking fuels the most?")

    with right:
        names = {f"{name} ({code})": code for code, name in sorted(COUNTRIES.items(), key=lambda kv: kv[1])}
        default = [k for k, v in names.items() if v in ("NGA", "KEN", "GHA", "ETH", "ZAF")]
        chosen = st.multiselect("Countries", list(names), default=default)
        years = st.slider("Years", 1990, 2025, (2010, 2024))

    if st.button("🔎 Ask the desk", type="primary", disabled=not question.strip() or not chosen):
        codes = [names[c] for c in chosen]
        outcome = run_live(lambda on_event: desk.ask(question, codes, years, on_event=on_event), "The desk is working…")

        if outcome is not None:
            st.session_state["last"] = outcome.run_id
            show_outcome(desk, outcome)


def show_outcome(desk: Desk, outcome: Outcome) -> None:
    if outcome.status == "paused" and outcome.draft is not None:
        st.info("✋ The brief is ready and waits for your approval before it is published. You can decide now or later in **Approvals**: the run is saved, so closing the app loses nothing.")
        with st.container(border=True):
            show_brief(outcome.draft, outcome.checks, outcome.folder / "data")
        decision_buttons(desk, outcome.run_id, outcome.pending[0].approval_id, outcome.checks)
    elif outcome.brief is not None:
        st.success("Done.")
        with st.container(border=True):
            show_brief(outcome.brief, outcome.checks, outcome.folder / "data")


def decision_buttons(desk: Desk, run_id: str, approval_id: str, checks: list[Check]) -> None:
    differs = sum(c.status != "matches" for c in checks)

    if differs:
        st.warning(f"{differs} number(s) in this draft are not in the data as written. Consider declining with a note.")

    note = st.text_input("Note for the desk (when declining)", key=f"note-{run_id}", placeholder="e.g. Check the 2015 figure for Nigeria.")
    a, b, _ = st.columns([1, 1, 3])

    if a.button("✅ Approve and publish", key=f"yes-{run_id}", type="primary"):
        finished = run_live(lambda on_event: desk.decide(run_id, {approval_id: True}, on_event=on_event), "Publishing…")

        if finished is not None and finished.brief is not None:
            st.success(f"Published. See **Published briefs**. Cost of this question: ${finished.cost_usd or 0:.4f}")
            st.balloons()

    if b.button("✋ Decline", key=f"no-{run_id}"):
        decision = oq.ApprovalDecision(decision="rejected", decided_by="desk user", reason=note or "Declined by the reviewer.")
        finished = run_live(lambda on_event: desk.decide(run_id, {approval_id: decision}, on_event=on_event), "Telling the desk…")

        if finished is not None:
            st.info("Declined: nothing was published.")


def approvals_page(desk: Desk) -> None:
    waiting = desk.runs(status="paused")

    if not waiting:
        st.markdown("<div class='card'>Nothing waits for a decision. Ask a question and the desk will ask you before it publishes.</div>", unsafe_allow_html=True)
        return

    for run in waiting:
        pending = run.pending[0]
        draft = draft_of(pending)
        question = (run.input or "").split("\n")[0]

        with st.expander(f"✋ {question}  ·  {run.updated_at:%d %b %H:%M}  ·  {run.run_id}", expanded=run.run_id == st.session_state.get("last")):
            if draft is None:
                st.json(pending.arguments)
                continue

            folder = desk.folder(run.run_id) / "data"
            checks = check(draft, folder)
            show_brief(draft, checks, folder)
            decision_buttons(desk, run.run_id, pending.approval_id, checks)


def published_page(desk: Desk) -> None:
    briefs = desk.published()

    if not briefs:
        st.markdown("<div class='card'>No brief has been published yet.</div>", unsafe_allow_html=True)
        return

    labels = {f"{p.brief.title}  ·  {p.run_id}": p for p in briefs}
    chosen = labels[st.selectbox("Brief", list(labels))]

    with st.container(border=True):
        show_brief(chosen.brief, chosen.checks, desk.folder(chosen.run_id) / "data")

    st.download_button("⬇️ Download as Markdown", chosen.markdown, file_name=f"{chosen.run_id}.md", mime="text/markdown")


ICONS = {"agent": "🤖", "llm": "💭", "tool": "⚙️"}
STATUS = {"ok": "ok", "error": "bad", "paused": "warn", "unfinished": "warn", "cancelled": "warn", "running": "info"}


def traces_page(desk: Desk) -> None:
    summaries = desk.traces.traces(limit=100, project=PROJECT)  # the store is shared with other apps

    if not summaries:
        st.markdown("<div class='card'>No traces yet: every question is traced here, offline.</div>", unsafe_allow_html=True)
        return

    table = pd.DataFrame(
        [
            {
                "started": s.start_time.strftime("%d %b %H:%M:%S"),
                "run": s.run_id,
                "status": s.status,
                "model calls": s.model_calls,
                "tool calls": s.tool_calls,
                "errors": s.errors,
                "tokens": s.input_tokens + s.output_tokens,
                "cost (USD)": round(s.cost_usd, 5) if s.cost_usd is not None else None,
                "trace": s.trace_id[:12],
            }
            for s in summaries
        ]
    )
    total = sum(s.cost_usd or 0 for s in summaries)
    a, b, c = st.columns(3)
    a.metric("Traces", len(summaries))
    b.metric("Model calls", int(table["model calls"].sum()))
    c.metric("Spent", f"${total:.4f}")
    st.dataframe(table, hide_index=True, use_container_width=True)

    chosen = st.selectbox("Open a trace", [f"{s.trace_id[:12]} · {s.run_id} · {s.start_time:%d %b %H:%M:%S}" for s in summaries])
    spans = desk.traces.spans(chosen.split(" · ")[0])
    depth: dict[str, int] = {}
    by_agent: dict[str, float] = {}

    with st.container(border=True):
        for span in spans:
            level = depth.get(span.parent_span_id or "", -1) + 1
            depth[span.span_id] = level
            cost = f" · ${span.cost_usd:.5f}" if span.cost_usd is not None else ""
            duration = f"{span.duration_ms / 1000:.2f}s" if span.duration_ms is not None else "…"
            css = STATUS.get(span.status, "info")
            error = f" <span class='pill bad'>{_escape(span.error or '')[:120]}</span>" if span.error else ""
            st.markdown(
                f"<div class='span' style='padding-left:{level * 1.4}rem'>{ICONS.get(span.kind, '•')} <b>{_escape(span.name)}</b> "
                f"<span class='pill {css}'>{span.status}</span><span class='muted'>{duration}{cost}</span>{error}</div>",
                unsafe_allow_html=True,
            )

            if span.cost_usd is not None:
                by_agent[span.agent or "?"] = by_agent.get(span.agent or "?", 0.0) + span.cost_usd

    if by_agent:
        st.caption("Cost by agent in this trace (USD)")
        st.bar_chart(pd.Series(by_agent, name="USD"), height=220)


# ============================================================================
# MAIN
# ============================================================================


def main() -> None:
    config = sidebar()
    st.markdown(
        "<div class='hero'><h1>🌍 Insight Desk</h1><p>Ask about African countries. Three agents fetch real development data, "
        "compute the answer in a sandbox, and write a brief where every number is checked against the data. "
        "Nothing is published until you approve it.</p></div>",
        unsafe_allow_html=True,
    )

    try:
        desk = open_desk(str(config.home), config.model, config.sandbox, config.image, config.python, config.budget_usd)
    except Exception as exc:  # noqa: BLE001 - a missing key, shown plainly
        st.error(f"The desk could not start: {exc}")
        return

    waiting = len(desk.runs(status="paused"))
    ask, inbox, published, traces = st.tabs(["🔎 Ask", f"✋ Approvals ({waiting})", "📰 Published briefs", "🧭 Traces"])

    with ask:
        ask_page(desk)

    with inbox:
        approvals_page(desk)

    with published:
        published_page(desk)

    with traces:
        traces_page(desk)


main()
