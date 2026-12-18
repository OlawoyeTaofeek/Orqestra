"""See what a run is doing, live and afterwards.

* ``ConsoleView``: a live terminal view of a run, drawn with rich.
* ``trace(llm, *sinks)``: record every run as a trace of spans (agents, model calls, tool calls), exported in the
  background. ``SQLiteTraceStore`` keeps them locally (the default); ``OTLPExporter`` sends them to any OpenTelemetry
  backend, with presets for LangSmith, Arize AX and Phoenix.
* ``Exporter`` / ``watch`` (events) and ``SpanExporter`` (spans): plug in your own.

Secrets are masked before anything is stored or sent (by field name and by credential shape).

Example:
    >>> import orqestra as oq
    >>> with oq.observability.trace(llm, oq.observability.SQLiteTraceStore("traces.db")):
    ...     agent.run("...")
"""

from orqestra.observability.exporters import ConsoleView, Exporter, OTLPExporter, SQLiteTraceStore, TraceSummary, watch
from orqestra.observability.queue import SpanExporter
from orqestra.observability.redaction import mask_secrets, scrub
from orqestra.observability.spans import Span, SpanBuilder, SpanEvent
from orqestra.observability.tracer import Tracer, trace

__all__ = [
    "ConsoleView",
    "Exporter",
    "OTLPExporter",
    "SQLiteTraceStore",
    "Span",
    "SpanBuilder",
    "SpanEvent",
    "SpanExporter",
    "TraceSummary",
    "Tracer",
    "mask_secrets",
    "scrub",
    "trace",
    "watch",
]
