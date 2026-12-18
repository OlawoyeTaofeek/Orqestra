# src/orqestra/tools/context.py
"""A ``ToolContext`` for calling a tool outside an agent run (scripts, tests, notebooks).

Inside a run the executor passes a real ``ToolCallContext``. When a tool that asks
for a context is called directly, ``StandaloneToolContext`` stands in: no run id,
a fresh call id, a key that is the same for the same tool and arguments, and an
``emit`` that reports to the ambient run context if one is active and does nothing otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from orqestra.core.context import emit_event
from orqestra.core.events import Event
from orqestra.core.ids import idempotency_key, new_call_id

__all__ = ["StandaloneToolContext"]


class StandaloneToolContext:
    """Satisfies the ``ToolContext`` protocol without a run."""

    __slots__ = ("attempt", "call_id", "deps", "idempotency_key", "run_id")

    def __init__(
        self,
        tool_name: str = "tool",
        arguments: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        attempt: int = 1,
        deps: Any = None,
    ) -> None:
        self.deps = deps
        self.run_id = run_id
        self.call_id = new_call_id()
        self.attempt = attempt
        self.idempotency_key = idempotency_key(run_id or "standalone", tool_name, arguments)

    def emit(self, event: Event) -> None:
        emit_event(event)

    def __repr__(self) -> str:
        return f"StandaloneToolContext(call_id={self.call_id!r}, attempt={self.attempt})"
