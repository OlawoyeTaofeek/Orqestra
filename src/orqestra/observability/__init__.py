"""See what a run is doing.

Exists today: ``ConsoleView``, a live terminal view drawn with rich, and the ``Exporter`` interface it implements.
Planned (ROADMAP Stage 6): span building, redaction, a local trace store, and OpenTelemetry, LangSmith and Arize
exporters on the same interface.

Example:
    >>> import orqestra as oq
    >>> with oq.observability.ConsoleView(llm):
    ...     agent.run("...")
"""

from orqestra.observability.exporters import ConsoleView, Exporter, watch

__all__ = ["ConsoleView", "Exporter", "watch"]
