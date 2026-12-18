"""Record every run as a trace: spans built from the event bus, exported off the run's path.

    >>> tracer = oq.observability.trace(llm)                # the local SQLite store (settings.telemetry)
    >>> tracer = oq.observability.trace(llm, OTLPExporter.langsmith(), SQLiteTraceStore())
    >>> agent.run("...")
    >>> tracer.close()                                       # or: with oq.observability.trace(llm): ...
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from types import TracebackType
from typing import Any, Self

from orqestra.core.errors import ConfigurationError, FeatureNotBuiltError
from orqestra.core.events import Event, Subscription
from orqestra.core.settings import Settings, TelemetrySettings, get_settings
from orqestra.observability.exporters.base import watch
from orqestra.observability.queue import SpanExporter, SpanQueue
from orqestra.observability.redaction import DEFAULT_KEYS
from orqestra.observability.spans import SpanBuilder

__all__ = ["Tracer", "trace"]


class Tracer:
    """An ``Exporter`` that turns events into spans and hands finished ones to ``sinks`` in the background.

    Args:
        sinks: Span exporters (``SQLiteTraceStore``, ``OTLPExporter``, your own ``SpanExporter``).
        redact_keys: Attribute names always masked; credential-shaped strings are masked as well.
        max_chars: The longest string kept in an attribute.
    """

    wants_text = False

    def __init__(self, sinks: Sequence[SpanExporter], *, redact_keys: Sequence[str] = DEFAULT_KEYS, max_chars: int = 2_000) -> None:
        self.sinks = list(sinks)
        self.builder = SpanBuilder(redact_keys=redact_keys, max_chars=max_chars)
        self.queue = SpanQueue(self.sinks)
        self._lock = threading.Lock()
        self._subscriptions: list[Subscription] = []
        self._closed = False

    def attach(self, target: Any) -> Self:
        """Trace the events of ``target`` (an ``LLM``, ``RunContext`` or ``EventBus``)."""
        self._subscriptions.append(watch(target, self))
        return self

    def export(self, event: Event) -> None:
        with self._lock:
            ended = self.builder.add(event)

        if ended:
            self.queue.put([span.model_copy(deep=True) for span in ended])

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until every finished span reached the sinks. Returns ``False`` on timeout."""
        return self.queue.flush(timeout)

    def shutdown(self) -> None:
        self.close()

    def close(self, timeout: float = 10.0) -> None:
        """Stop tracing: running spans are exported as ``unfinished``, queued ones are sent, sinks are shut down."""
        if self._closed:
            return

        self._closed = True

        for subscription in self._subscriptions:
            subscription.unsubscribe()

        self._subscriptions.clear()

        with self._lock:
            left = self.builder.flush()

        if left:
            self.queue.put(left)

        self.queue.close(timeout)

    @property
    def dropped(self) -> int:
        """Spans dropped because the export queue was full."""
        return self.queue.dropped

    @property
    def failures(self) -> int:
        """Batches a sink failed to take (each is logged)."""
        return self.queue.failures

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        self.close()


def trace(target: Any, *sinks: SpanExporter, settings: Settings | None = None) -> Tracer:
    """Trace every run on ``target``'s bus.

    Without ``sinks``, they come from ``settings.telemetry`` (``llm.yml`` ``telemetry:``): ``sqlite`` (the default)
    stores traces locally; ``otlp`` sends them to ``otlp_endpoint`` with ``otlp_headers``. ``enabled: false``
    returns a tracer that keeps nothing.
    """
    config = (settings or getattr(target, "settings", None) or get_settings()).telemetry
    keys = tuple(dict.fromkeys([*DEFAULT_KEYS, *config.redact_keys]))
    chosen = list(sinks) if sinks else _from_settings(config)

    return Tracer(chosen, redact_keys=keys, max_chars=max(config.preview_chars, 200)).attach(target)


def _from_settings(config: TelemetrySettings) -> list[SpanExporter]:
    from orqestra.observability.exporters.otlp import OTLPExporter
    from orqestra.observability.exporters.sqlite import SQLiteTraceStore

    if not config.enabled:
        return []

    chosen: list[SpanExporter] = []

    for name in config.exporters:
        if name == "sqlite":
            chosen.append(SQLiteTraceStore(config.resolved_sqlite_path()))
        elif name == "otlp":
            if not config.otlp_endpoint:
                raise ConfigurationError("telemetry.exporters has 'otlp' but telemetry.otlp_endpoint is not set.")

            chosen.append(OTLPExporter(config.otlp_endpoint, headers=config.otlp_headers))
        elif name == "cloud":
            raise FeatureNotBuiltError("The Orqestra cloud trace exporter is not built yet (ROADMAP Stage 9).")
        # "console" is the live view: use ConsoleView, which draws as the run happens rather than after.

    return chosen
