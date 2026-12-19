"""Exporting off the run's path: a background thread hands batches of spans to each sink.

A slow or failing sink (a down collector, a locked database) never slows or fails a run: spans wait in a bounded
queue, a failing sink is logged and counted, and when the queue is full the newest spans are dropped and counted.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from orqestra.observability.spans import Span

__all__ = ["SpanExporter", "SpanQueue"]

logger = logging.getLogger("orqestra.observability")


@runtime_checkable
class SpanExporter(Protocol):
    """Receives finished spans in batches, on the queue's thread. May raise: the queue logs it and carries on."""

    def export_spans(self, spans: Sequence[Span]) -> None: ...

    def shutdown(self) -> None: ...


class SpanQueue:
    """Batches spans to ``sinks`` on one daemon thread.

    Args:
        sinks: Where spans go.
        max_queue: Spans held at most; beyond it new spans are dropped (``dropped`` counts them).
        max_batch: The most spans handed to a sink at once.
        interval: Seconds between exports while spans trickle in.
    """

    def __init__(self, sinks: Sequence[SpanExporter], *, max_queue: int = 10_000, max_batch: int = 256, interval: float = 0.5) -> None:
        self.sinks = list(sinks)
        self.max_queue = max_queue
        self.max_batch = max_batch
        self.interval = interval
        self.dropped = 0
        self.failures = 0
        self.exported = 0
        self._items: deque[tuple[Span, bool]] = deque()  # (span, only for sinks that take updates)
        self._lock = threading.Condition()
        self._busy = False
        self._closed = False
        self._thread = threading.Thread(target=self._work, name="orqestra-trace-export", daemon=True)
        self._thread.start()

    def put(self, spans: Sequence[Span], *, updates_only: bool = False) -> None:
        """Queue ``spans``. ``updates_only``: early copies of running spans, sent only to sinks with ``accepts_updates``."""
        with self._lock:
            if self._closed:
                return

            room = self.max_queue - len(self._items)

            if room < len(spans):
                self.dropped += len(spans) - max(room, 0)

            self._items.extend((span, updates_only) for span in spans[: max(room, 0)])
            self._lock.notify_all()

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until every queued span was handed to the sinks. Returns ``False`` on timeout."""
        deadline = time.monotonic() + timeout

        with self._lock:
            self._lock.notify_all()

            while self._items or self._busy:
                left = deadline - time.monotonic()

                if left <= 0:
                    return False

                self._lock.wait(min(left, 0.05))

        return True

    def close(self, timeout: float = 10.0) -> None:
        """Export what is queued, stop the thread and shut every sink down (safe to call twice)."""
        if self._closed:
            return

        self.flush(timeout)

        with self._lock:
            self._closed = True
            self._lock.notify_all()

        self._thread.join(timeout)

        for sink in self.sinks:
            try:
                sink.shutdown()
            except Exception:
                logger.warning("Trace exporter %s failed to shut down.", type(sink).__name__, exc_info=True)

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._items and not self._closed:
                    self._lock.wait(self.interval)

                if not self._items and self._closed:
                    return

                batch = [self._items.popleft() for _ in range(min(self.max_batch, len(self._items)))]
                self._busy = True

            for sink in self.sinks:
                # An early copy of a running span goes only to sinks that replace it when it ends (``accepts_updates``).
                live = getattr(sink, "accepts_updates", False)
                chosen = [span for span, early in batch if live or not early]

                if not chosen:
                    continue

                try:
                    sink.export_spans(chosen)
                except Exception:
                    self.failures += 1
                    logger.warning("Trace exporter %s failed; %d spans not sent there.", type(sink).__name__, len(chosen), exc_info=True)

            with self._lock:
                self.exported += sum(1 for _, early in batch if not early)
                self._busy = False
                self._lock.notify_all()
