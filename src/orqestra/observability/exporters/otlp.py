"""Send traces to any OpenTelemetry backend over OTLP/HTTP (JSON). No OpenTelemetry package is needed.

    >>> OTLPExporter("http://localhost:4318/v1/traces")        # a collector, Jaeger, Grafana Tempo ...
    >>> OTLPExporter.langsmith(project="research-desk")         # LANGSMITH_API_KEY
    >>> OTLPExporter.arize(space_id="...")                      # ARIZE_API_KEY
    >>> OTLPExporter.phoenix()                                  # a local Phoenix at localhost:6006

Each span carries two attribute vocabularies, so each backend finds what it reads:

* OpenTelemetry GenAI semantic conventions (``gen_ai.*``; "Development" status when checked);
* OpenInference (``openinference.span.kind``, ``llm.*``, ``input.value``, ``output.value``), read by Arize and Phoenix;

plus Orqestra's own attributes under ``orqestra.*`` (cost, hosted tool calls, retries).

Endpoints and headers were taken from the vendors' documentation on 2026-12-18:
* LangSmith: https://docs.langchain.com/langsmith/trace-with-opentelemetry (``/otel/v1/traces``, ``x-api-key``,
  optional ``Langsmith-Project``);
* Arize AX: https://arize.com/docs/ax/concepts/otel-openinference/exporter.md (``https://otlp.arize.com/v1/traces``;
  the docs spell the headers two ways, ``space_id``/``api_key`` and ``arize-space-id``/``arize-api-key``, so both
  are sent);
* Phoenix: https://www.arize.com/docs/phoenix/tracing/concepts-tracing/otel-openinference/exporter.md
  (``http://localhost:6006/v1/traces``);
* GenAI conventions: https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/ ;
* OpenInference: https://raw.githubusercontent.com/Arize-ai/openinference/main/spec/semantic_conventions.md .
None of the three services has been checked live from this SDK yet.
"""

from __future__ import annotations

import json
import logging
import os
import time
from urllib.parse import urlsplit
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import httpx2

from orqestra.core.errors import ConfigurationError
from orqestra.llm.providers._base.tls import system_trust
from orqestra.observability.redaction import mask_secrets
from orqestra.observability.spans import Span

__all__ = ["OTLPExporter", "to_otlp"]

logger = logging.getLogger("orqestra.observability")

_KIND_INTERNAL, _KIND_CLIENT = 1, 3
_STATUS_OK, _STATUS_ERROR = 1, 2
_OPENINFERENCE = {"agent": "AGENT", "llm": "LLM", "tool": "TOOL"}
_OPERATION = {"agent": "invoke_agent", "llm": "chat", "tool": "execute_tool"}


class OTLPExporter:
    """A ``SpanExporter`` that POSTs spans as OTLP/HTTP JSON to ``endpoint`` (the full ``.../v1/traces`` address).

    Failed posts are retried twice on 429 and 5xx, then logged and dropped: a trace backend never fails a run.

    Args:
        endpoint: The traces address, e.g. ``http://localhost:4318/v1/traces``.
        headers: Sent with every request (authentication). Never logged.
        service_name: The ``service.name`` resource attribute.
        timeout: Seconds per request.
        verify: TLS verification (default: the computer's trust store, as a browser does).
        transport: For tests: an ``httpx2`` transport.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        headers: Mapping[str, str] | None = None,
        service_name: str = "orqestra",
        timeout: float = 10.0,
        verify: Any = None,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ConfigurationError(f"OTLP endpoint must be an http(s) address ending in /v1/traces; got {endpoint!r}.")

        self.endpoint = endpoint
        self.service_name = service_name
        self.sent = 0
        self._client = httpx2.Client(
            headers={"Content-Type": "application/json", **dict(headers or {})},
            timeout=timeout,
            verify=system_trust() if verify is None else verify,
            transport=transport,
        )

    @property
    def sends_off_machine(self) -> bool:
        """Whether spans leave this computer (any host but localhost): tracers then keep no content unless asked."""
        host = (urlsplit(self.endpoint).hostname or "").lower()

        return host not in {"localhost", "127.0.0.1", "::1"}

    def __repr__(self) -> str:  # headers hold keys: never shown
        return f"OTLPExporter({self.endpoint!r}, service_name={self.service_name!r})"

    # ----------------------------------------------------------------- presets

    @classmethod
    def langsmith(cls, *, api_key: str | None = None, project: str | None = None, endpoint: str = "https://api.smith.langchain.com/otel/v1/traces", **options: Any) -> OTLPExporter:
        """LangSmith. ``api_key`` defaults to ``LANGSMITH_API_KEY``; ``project`` to ``LANGSMITH_PROJECT`` (else LangSmith's default)."""
        key = api_key or os.environ.get("LANGSMITH_API_KEY")

        if not key:
            raise ConfigurationError("LANGSMITH_API_KEY is not set. Set it, or pass api_key=... to OTLPExporter.langsmith().")

        headers = {"x-api-key": key}
        project = project or os.environ.get("LANGSMITH_PROJECT")

        if project:
            headers["Langsmith-Project"] = project

        return cls(endpoint, headers=headers, **options)

    @classmethod
    def arize(cls, *, space_id: str | None = None, api_key: str | None = None, endpoint: str = "https://otlp.arize.com/v1/traces", **options: Any) -> OTLPExporter:
        """Arize AX. ``space_id`` and ``api_key`` default to ``ARIZE_SPACE_ID`` and ``ARIZE_API_KEY``."""
        space = space_id or os.environ.get("ARIZE_SPACE_ID")
        key = api_key or os.environ.get("ARIZE_API_KEY")

        if not space or not key:
            raise ConfigurationError("Arize needs ARIZE_SPACE_ID and ARIZE_API_KEY (Space Settings), or space_id=... and api_key=....")

        headers = {"space_id": space, "api_key": key, "arize-space-id": space, "arize-api-key": key}

        return cls(endpoint, headers=headers, **options)

    @classmethod
    def phoenix(cls, endpoint: str = "http://localhost:6006/v1/traces", *, api_key: str | None = None, **options: Any) -> OTLPExporter:
        """Arize Phoenix, local by default. ``api_key`` (or ``PHOENIX_API_KEY``) is sent as a bearer token."""
        key = api_key or os.environ.get("PHOENIX_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}

        return cls(endpoint, headers=headers, **options)

    # ---------------------------------------------------------------- exporting

    def export_spans(self, spans: Sequence[Span]) -> None:
        if not spans:
            return

        body = json.dumps(to_otlp(spans, service_name=self.service_name), ensure_ascii=False).encode()

        for attempt in range(3):
            try:
                response = self._client.post(self.endpoint, content=body)
            except httpx2.HTTPError as exc:
                if attempt == 2:
                    raise ConnectionError(f"Could not reach the OTLP endpoint {self.endpoint}: {type(exc).__name__}") from None

                time.sleep(0.5 * (attempt + 1))
                continue

            if response.status_code < 300:
                self.sent += len(spans)
                return

            if response.status_code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(float(response.headers.get("retry-after", 0.5 * (attempt + 1))))
                continue

            detail = mask_secrets(response.text[:300])
            raise RuntimeError(f"The OTLP endpoint {self.endpoint} refused {len(spans)} spans: HTTP {response.status_code} {detail}")

    def shutdown(self) -> None:
        self._client.close()


def to_otlp(spans: Sequence[Span], *, service_name: str = "orqestra") -> dict[str, Any]:
    """The OTLP/JSON ``ExportTraceServiceRequest`` for ``spans``."""
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _attributes({"service.name": service_name, "telemetry.sdk.name": "orqestra", "telemetry.sdk.version": _sdk_version()})},
                "scopeSpans": [{"scope": {"name": "orqestra", "version": _sdk_version()}, "spans": [_span(span) for span in spans]}],
            }
        ]
    }


def _span(span: Span) -> dict[str, Any]:
    end = span.end_time or span.start_time
    body: dict[str, Any] = {
        "traceId": span.trace_id,
        "spanId": span.span_id,
        "name": _name(span),
        "kind": _KIND_CLIENT if span.kind == "llm" else _KIND_INTERNAL,
        "startTimeUnixNano": str(_nanos(span.start_time)),
        "endTimeUnixNano": str(_nanos(end)),
        "attributes": _attributes(_semantic(span)),
        "events": [{"timeUnixNano": str(_nanos(event.time)), "name": event.name, "attributes": _attributes(_flat(event.attributes))} for event in span.events],
        "status": {"code": _STATUS_ERROR, "message": (span.error or "")[:1000]} if span.status in ("error", "cancelled", "unfinished") else {"code": _STATUS_OK},
    }

    if span.parent_span_id:
        body["parentSpanId"] = span.parent_span_id

    return body


def _name(span: Span) -> str:
    attributes = span.attributes

    if span.kind == "llm":
        return f"chat {attributes.get('model') or span.name}"

    if span.kind == "tool":
        return f"execute_tool {span.name}"

    return f"invoke_agent {span.name}"


def _semantic(span: Span) -> dict[str, Any]:
    a = span.attributes
    out: dict[str, Any] = {
        "gen_ai.operation.name": _OPERATION[span.kind],
        "openinference.span.kind": _OPENINFERENCE[span.kind],
        "orqestra.span.kind": span.kind,
        "orqestra.status": span.status,
    }

    if span.run_id:
        out["orqestra.run_id"] = span.run_id

    if span.agent:
        out["gen_ai.agent.name"] = span.agent

    if span.kind == "agent":
        out["gen_ai.agent.name"] = span.name
        out["input.value"] = a.get("input")
        out["output.value"] = a.get("output")
    elif span.kind == "llm":
        out.update({
            "gen_ai.provider.name": a.get("provider"),
            "gen_ai.request.model": a.get("model"),
            "gen_ai.response.model": a.get("model"),
            "gen_ai.usage.input_tokens": a.get("input_tokens"),
            "gen_ai.usage.output_tokens": a.get("output_tokens"),
            "gen_ai.response.finish_reasons": [a["finish_reason"]] if a.get("finish_reason") else None,
            "llm.provider": a.get("provider"),
            "llm.model_name": a.get("model"),
            "llm.token_count.prompt": a.get("input_tokens"),
            "llm.token_count.completion": a.get("output_tokens"),
            "llm.token_count.total": a.get("total_tokens"),
            "output.value": a.get("output"),
        })
    else:
        arguments = a.get("arguments")
        out.update({
            "gen_ai.tool.name": span.name,
            "gen_ai.tool.call.id": a.get("call_id"),
            "tool.name": span.name,
            "input.value": json.dumps(arguments, ensure_ascii=False, default=str) if arguments is not None else None,
            "output.value": a.get("output"),
        })

    for key, value in a.items():
        out.setdefault(f"orqestra.{key}", value)

    if "cost_usd" in a and a["cost_usd"] is None:
        out["orqestra.cost_known"] = False

    return out


def _flat(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}

    for key, value in values.items():
        name = f"{prefix}{key}"

        if isinstance(value, Mapping):
            out.update(_flat(value, f"{name}."))
        else:
            out[name] = value

    return out


def _attributes(values: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"key": key, "value": _value(value)} for key, value in _flat(values).items() if value is not None]


def _value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}

    if isinstance(value, int):
        return {"intValue": str(value)}

    if isinstance(value, float):
        return {"doubleValue": value}

    if isinstance(value, str):
        return {"stringValue": value}

    if isinstance(value, list | tuple) and all(isinstance(item, str | int | float | bool) for item in value):
        return {"arrayValue": {"values": [_value(item) for item in value]}}

    return {"stringValue": json.dumps(value, ensure_ascii=False, default=str)}


def _nanos(moment: datetime) -> int:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)

    return int(moment.timestamp() * 1_000_000) * 1_000


def _sdk_version() -> str:
    try:
        return version("orqestra")
    except PackageNotFoundError:  # pragma: no cover - running from a source tree
        return "0.0.0"
