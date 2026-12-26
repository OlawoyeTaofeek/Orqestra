"""Market Entry Desk from the terminal, with the trace UI.

    python run.py "A Lagos payments startup serving small shops" --markets KEN GHA --language Swahili --ui
    python run.py --pending                          # runs waiting for a decision
    python run.py --decide m-1a2b3c --approve        # publish (or --decline)

Keys come from the environment (or a .env file): OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY for the models
and TAVILY_API_KEY for web search. With --ui the trace UI runs at http://127.0.0.1:7860 while the team works.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from market_entry import DeskConfig, MarketEntryDesk, Outcome
from market_entry.models import to_markdown
from rich.console import Console
from rich.markdown import Markdown

import orqestra as oq

console = Console(highlight=False)


def show(outcome: Outcome) -> None:
    cost = f"${outcome.cost_usd:.4f}" if outcome.cost_usd is not None else "unknown (a price was missing)"

    if outcome.status == "paused":
        draft = outcome.draft
        console.rule("[bold]Waiting for your decision")
        if draft is not None:
            console.print(Markdown(to_markdown(draft, [])))
        for item in outcome.pending:
            console.print(f"\n[bold]{item.tool_name}[/] needs approval  (approval id [cyan]{item.approval_id}[/])")
        console.print(f"\nRun [cyan]{outcome.run_id}[/] is saved; cost so far {cost}. Decide any time, from any process:")
        console.print(f"  python run.py --decide {outcome.run_id} --approve      (or --decline)")
        return

    console.rule(f"[bold green]Published: {outcome.published}" if outcome.published else "[bold yellow]Finished, not published (declined)")
    if outcome.memo is not None:
        console.print(Markdown(to_markdown(outcome.memo, outcome.checks)))
    matched = sum(c.status == "matches" for c in outcome.checks)
    console.print(f"\nNumbers checked against the data: {matched}/{len(outcome.checks)} match. Total cost {cost}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Market Entry Desk: which African market to enter, and how.")
    parser.add_argument("business", nargs="?", help="what the business does and wants")
    parser.add_argument("--markets", nargs="+", default=[], help="ISO3 codes or names, e.g. KEN GHA RWA")
    parser.add_argument("--language", help="also write the summary in this language (Swahili, French, Yoruba...)")
    parser.add_argument("--years", nargs=2, type=int, default=(2012, 2025), metavar=("FROM", "TO"))
    parser.add_argument("--approve", action="store_true", help="approve publishing")
    parser.add_argument("--decline", action="store_true", help="decline publishing")
    parser.add_argument("--decide", metavar="RUN_ID", help="decide on a paused run")
    parser.add_argument("--pending", action="store_true", help="list runs waiting for a decision")
    parser.add_argument("--home", type=Path, default=Path.home() / ".market-entry-desk")
    parser.add_argument("--sandbox", choices=("docker", "subprocess", "auto"), default="docker")
    parser.add_argument("--image", default="python:3.12-slim")
    parser.add_argument("--python", default="python", help="the Python command inside the image")
    parser.add_argument("--budget", type=float, default=0.75, help="most one question may cost, in USD")
    parser.add_argument("--ui", action="store_true", help="serve the trace UI while the team works")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / "src" / ".env")
        load_dotenv()
    except ImportError:
        pass

    config = DeskConfig(home=args.home, sandbox=args.sandbox, image=args.image, python=args.python, budget_usd=args.budget)
    desk = MarketEntryDesk(config)
    server = None

    if args.ui:
        from orqestra.ui import TraceServer

        server = TraceServer(desk.traces, port=args.port).start()
        console.print(f"Trace UI: [bold cyan]{server.url}[/]  (project market-entry-desk)")

    try:
        if args.pending:
            for run in desk.pending():
                console.print(f"[cyan]{run.run_id}[/]  waiting for {', '.join(p.tool_name for p in run.pending)}  ({run.updated_at:%Y-%m-%d %H:%M})")
            return 0

        if args.decide:
            waiting = next((run for run in desk.pending() if run.run_id == args.decide), None)
            if waiting is None or args.approve == args.decline:
                console.print("Give a paused run id and exactly one of --approve or --decline (see --pending).")
                return 2
            with oq.observability.ConsoleView(desk.bus, console=console):
                outcome = desk.decide(args.decide, {p.approval_id: args.approve for p in waiting.pending})
            show(outcome)
        elif not args.business and server is not None:  # `run.py --ui` on its own: just browse the traces
            console.print("No question given: serving the trace UI only. Ask one from another terminal (python run.py \"...\" --markets KEN GHA).")
        else:
            if not args.business or not args.markets:
                parser.print_help()
                return 2
            with oq.observability.ConsoleView(desk.bus, console=console):
                outcome = desk.ask(args.business, args.markets, years=tuple(args.years), language=args.language)
            if outcome.status == "paused" and (args.approve or args.decline):
                with oq.observability.ConsoleView(desk.bus, console=console):
                    outcome = desk.decide(outcome.run_id, {p.approval_id: args.approve for p in outcome.pending})
            show(outcome)

        if server is not None:
            console.print(f"\nTrace UI still running at [bold cyan]{server.url}[/]. Ctrl+C to stop.")
            try:
                while True:
                    input()
            except (KeyboardInterrupt, EOFError):
                pass
        return 0
    finally:
        if server is not None:
            server.stop()
        desk.close()


if __name__ == "__main__":
    sys.exit(main())
