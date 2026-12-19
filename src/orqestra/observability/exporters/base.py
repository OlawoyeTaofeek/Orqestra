"""The seam every trace exporter plugs into.

An exporter receives the SDK's lifecycle events (``orqestra.core.events``) as they happen. The console view is
the first one; OpenTelemetry, LangSmith and Arize exporters are planned on the same interface (ROADMAP Stage 6), so
code that attaches an exporter today will not change when those arrive.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from orqestra.core.events import Event, EventBus, Subscription

__all__ = ["Exporter", "bus_of", "watch"]


@runtime_checkable
class Exporter(Protocol):
    """Receives events one at a time. ``export`` must not raise for ordinary events and must return quickly."""

    #: Whether the exporter wants streamed model text (``llm.text.delta``); it is high volume, so off unless asked.
    wants_text: bool

    def export(self, event: Event) -> None:
        """Handle one event."""
        ...

    def shutdown(self) -> None:
        """Flush and release anything held. Called once, when the exporter is detached."""
        ...


def bus_of(target: Any) -> EventBus:
    """The event bus of ``target``: an ``EventBus``, or anything with a ``bus`` (an ``LLM``, a ``RunContext``)."""
    if isinstance(target, EventBus):
        return target

    bus = getattr(target, "bus", None)

    if isinstance(bus, EventBus):
        return bus

    raise TypeError(
        f"Cannot watch {type(target).__name__}: pass an LLM, a RunContext or an EventBus "
        "(agents use the bus of the LLM they run on)."
    )


def watch(target: Any, exporter: Exporter) -> Subscription:
    """Send every event on ``target``'s bus to ``exporter``. Call the returned subscription to stop."""
    wanted = [name for name, wants in (("llm.text.delta", exporter.wants_text), ("llm.content", getattr(exporter, "wants_content", False))) if wants]
    types = ("*", *wanted) if wanted else ()

    return bus_of(target).subscribe(exporter.export, *types, name=type(exporter).__name__)
