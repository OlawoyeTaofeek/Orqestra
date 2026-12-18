"""Insight Desk in the terminal: watch the agents work live, then approve (or not) before the brief is published.

    python apps/insight_desk/run.py "How has access to electricity changed?" --countries NGA KEN ETH --years 2010 2024
    python apps/insight_desk/run.py "..." --approve            # approve without asking
    python apps/insight_desk/run.py --pending                  # list runs waiting for a decision
    python apps/insight_desk/run.py --decide q-1a2b3c --approve

Needs the key for the model (OPENAI_API_KEY for the default) and Docker for the sandbox (or --sandbox subprocess on a
machine you trust). Everything is kept in --home (default ~/.insight-desk): runs, traces, data and published briefs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))

from insight_desk import Brief, Check, Desk, DeskConfig, Outcome, draft_of

import orqestra as oq

console = Console(highlight=False)


def show(brief: Brief, checks: list[Check], title: str) -> None:
    console.print(Panel(brief.summary, title=f"[bold]{title}: {brief.title}[/]", title_align="left", border_style="green"))
    table = Table(box=box.SIMPLE_HEAD, expand=True)
    table.add_column("finding", ratio=4)
    table.add_column("number", no_wrap=True)
    table.add_column("check", no_wrap=True)
    marks = {"matches": "[green]✓ in the data[/]", "differs": "[red]✗ differs[/]", "no data": "[yellow]? not in the data[/]"}

    for item in checks:
        actual = f" (data: {item.actual:g})" if item.status == "differs" and item.actual is not None else ""
        finding = item.finding
        table.add_row(finding.statement, f"{finding.country} {finding.year}: {finding.value:g}{actual}", marks[item.status])

    console.print(table)
    console.print(f"[dim]Method:[/] {brief.method}")

    for caveat in brief.caveats:
        console.print(f"[dim]Caveat:[/] {caveat}")


def settle(desk: Desk, outcome: Outcome, approve: bool | None) -> Outcome:
    while outcome.status == "paused":
        if outcome.draft is not None:
            show(outcome.draft, outcome.checks, "Draft waiting for approval")

        decisions = {}

        for pending in outcome.pending:
            answer = approve if approve is not None else console.input(f"Approve [bold]{pending.tool_name}[/]? [y/N] ").strip().lower() in ("y", "yes")
            decisions[pending.approval_id] = answer

        with oq.observability.ConsoleView(desk.llm, console=console):
            outcome = desk.decide(outcome.run_id, decisions)

    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the Insight Desk a question about African countries.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--countries", nargs="*", default=["NGA", "KEN", "GHA", "ZAF"])
    parser.add_argument("--years", nargs=2, type=int, default=[2010, 2025])
    parser.add_argument("--model", default="openai:gpt-4o-mini")
    parser.add_argument("--home", type=Path, default=Path.home() / ".insight-desk")
    parser.add_argument("--sandbox", choices=["docker", "subprocess"], default="docker")
    parser.add_argument("--image", default="python:3.12-slim")
    parser.add_argument("--python", default="python", help="the Python command inside the image")
    parser.add_argument("--budget", type=float, default=0.30)
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--approve", action="store_true", default=None)
    decision.add_argument("--decline", action="store_true", default=None)
    parser.add_argument("--pending", action="store_true", help="list runs waiting for a decision")
    parser.add_argument("--decide", metavar="RUN_ID", help="decide on a paused run")
    args = parser.parse_args()
    approve = True if args.approve else False if args.decline else None

    config = DeskConfig(home=args.home, model=args.model, sandbox=args.sandbox, image=args.image, python=args.python, budget_usd=args.budget)
    desk = Desk(config)

    try:
        if args.pending:
            for run in desk.runs(status="paused"):
                console.print(f"{run.run_id}  {run.updated_at:%Y-%m-%d %H:%M}  waits for: {', '.join(p.tool_name for p in run.pending)}  {run.input!r:.80}")
            return

        if args.decide:
            found = next((r for r in desk.runs(status="paused") if r.run_id == args.decide), None)

            if found is None:
                console.print(f"[red]No paused run {args.decide}.[/]")
                return

            outcome = Outcome(found.run_id, "paused", None, found.pending, [], None, desk.folder(found.run_id), draft=next(
                (d for p in found.pending if (d := draft_of(p)) is not None), None))
        else:
            if not args.question:
                parser.error("give a question (or --pending / --decide)")

            with oq.observability.ConsoleView(desk.llm, console=console):
                outcome = desk.ask(args.question, args.countries, (args.years[0], args.years[1]))

        outcome = settle(desk, outcome, approve)

        if outcome.brief is not None:
            show(outcome.brief, outcome.checks, "Brief")

        cost = f"${outcome.cost_usd:.4f}" if outcome.cost_usd is not None else "unknown"
        console.print(f"\nRun {outcome.run_id}: {outcome.status}, cost {cost}. Files: {outcome.folder}")
        console.print(f"Trace: orqestra traces list --db {args.home / 'traces.db'}")
    finally:
        desk.close()


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / "src" / ".env")
    main()
