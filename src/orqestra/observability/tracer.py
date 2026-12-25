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
from orqestra.observability.spans import CaptureMode, Span, SpanBuilder

__all__ = ["Tracer", "trace"]


class Tracer:
    """An ``Exporter`` that turns events into spans and hands finished ones to ``sinks`` in the background.

    Args:
        sinks: Span exporters (``SQLiteTraceStore``, ``OTLPExporter``, your own ``SpanExporter``).
        redact_keys: Attribute names always masked; credential-shaped strings are masked as well.
        max_chars: The longest string kept in an attribute.
        capture: ``"full"`` also keeps each model call's messages, offered tools and reply in full (redacted and capped
            at ``max_content_chars`` each); ``"metadata"`` keeps no prompts, replies or tool payloads. Left out, it is
            ``"full"`` only in development (no ``environment``, or ``"development"``, ``"dev"``, ``"local"``,
            ``"test"``) with every sink on this machine; otherwise ``"metadata"``, so customer content is not kept in
            production or sent to an OTLP backend unless you ask for it with ``capture="full"``.
        project: Groups traces (a project in the trace UI). From your application, never from the model.
        environment: ``"development"``, ``"production"``... shown and filterable.
        tags: Labels put on every span.
        description: One line about the project, shown in the trace UI.
    """

    wants_text = False

    def __init__(
        self,
        sinks: Sequence[SpanExporter],
        *,
        redact_keys: Sequence[str] = DEFAULT_KEYS,
        max_chars: int = 2_000,
        capture: CaptureMode | None = None,
        max_content_chars: int = 20_000,
        project: str | None = None,
        environment: str | None = None,
        tags: Sequence[str] = (),
        description: str | None = None,
    ) -> None:
        self.sinks = list(sinks)
        capture = default_capture(environment, self.sinks) if capture is None else capture
        self.capture: CaptureMode = capture
        self.wants_content = capture == "full"
        self.labels = {
            key: value
            for key, value in {"project": project, "environment": environment, "tags": list(tags) or None, "project_description": description}.items()
            if value is not None
        }
        self.builder = SpanBuilder(redact_keys=redact_keys, max_chars=max_chars, capture=capture, max_content_chars=max_content_chars)
        self.queue = SpanQueue(self.sinks)
        self._live = any(getattr(sink, "accepts_updates", False) for sink in self.sinks)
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
            opened = self.builder.take_opened() if self._live else []
            ended = [span.model_copy(deep=True) for span in ended]

        if opened:  # queued before the ended ones: a sink that takes updates keeps the last version it was given
            self.queue.put([self._labelled(span) for span in opened], updates_only=True)
        if ended:
            self.queue.put([self._labelled(span) for span in ended])

    def _labelled(self, span: Span) -> Span:
        if self.labels:
            span.attributes = {**self.labels, **span.attributes}

        return span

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
            self.queue.put([self._labelled(span) for span in left])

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


def trace(
    target: Any,
    *sinks: SpanExporter,
    settings: Settings | None = None,
    capture: CaptureMode | None = None,
    project: str | None = None,
    environment: str | None = None,
    tags: Sequence[str] = (),
    description: str | None = None,
) -> Tracer:
    """Trace every run on ``target``'s bus.

    Without ``sinks``, they come from ``settings.telemetry`` (``llm.yml`` ``telemetry:``): ``sqlite`` (the default)
    stores traces locally; ``otlp`` sends them to ``otlp_endpoint`` with ``otlp_headers``. ``enabled: false``
    returns a tracer that keeps nothing. See ``Tracer`` for ``capture``, ``project``, ``environment`` and ``tags``;
    open the stored traces with ``orqestra ui``.
    """
    config = (settings or getattr(target, "settings", None) or get_settings()).telemetry
    keys = tuple(dict.fromkeys([*DEFAULT_KEYS, *config.redact_keys]))
    chosen = list(sinks) if sinks else _from_settings(config)
    tracer = Tracer(
        chosen, redact_keys=keys, max_chars=max(config.preview_chars, 200), capture=capture, project=project,
        environment=environment, tags=tags, description=description,
    )

    return tracer.attach(target)


DEVELOPMENT = frozenset({"development", "dev", "local", "test", "testing"})


def default_capture(environment: str | None, sinks: Sequence[SpanExporter]) -> CaptureMode:
    """What a tracer keeps when ``capture`` is not given: content only in development, and only on this machine."""
    local = environment is None or environment.strip().lower() in DEVELOPMENT
    leaves = any(getattr(sink, "sends_off_machine", False) for sink in sinks)

    return "full" if local and not leaves else "metadata"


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
