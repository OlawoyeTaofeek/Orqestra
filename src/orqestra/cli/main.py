"""The ``orqestra`` command. Built so far: ``orqestra traces`` (read the local trace store)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orqestra", description="Orqestra command line.")
    commands = parser.add_subparsers(dest="command")

    traces = commands.add_parser("traces", help="list traces, or show one as a tree")
    traces.add_argument("action", nargs="?", choices=("list", "show"), default="list")
    traces.add_argument("trace_id", nargs="?", help="the trace to show (a prefix is enough)")
    traces.add_argument("--db", help="the trace store (default: telemetry.sqlite_path from llm.yml or the environment)")
    traces.add_argument("--limit", type=int, default=20)

    arguments = parser.parse_args(argv)

    if arguments.command != "traces":
        parser.print_help()
        return 0 if arguments.command is None else 2

    from rich.console import Console

    from orqestra.cli.commands.traces import list_traces, show_trace
    from orqestra.core.settings import get_settings
    from orqestra.observability.exporters.sqlite import SQLiteTraceStore

    console = Console(highlight=False)
    store = SQLiteTraceStore(arguments.db or get_settings().telemetry.resolved_sqlite_path())

    if arguments.action == "list":
        list_traces(store, console, limit=arguments.limit)
        return 0

    if not arguments.trace_id:
        console.print("Give the trace to show: orqestra traces show <id>")
        return 2

    try:
        show_trace(store, console, arguments.trace_id)
    except KeyError as exc:
        console.print(f"[red]{exc.args[0]}[/]")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
