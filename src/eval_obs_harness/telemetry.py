"""Single telemetry export path: OTLP to the OpenTelemetry Collector only.

Agent code never imports Prometheus/Loki/Tempo clients. The collector fans out
to Prometheus (metrics), Loki (logs), and Tempo (traces). When
``OTEL_EXPORTER_OTLP_ENDPOINT`` is unset, spans/metrics are still created
locally but nothing is exported, so the harness runs without the PLTG stack.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import metrics, propagate, trace
from opentelemetry.context import Context
from opentelemetry.metrics import Counter, Histogram
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.trace import Span

from . import __version__

LOG = logging.getLogger("eval_obs_harness.telemetry")
_CONFIGURED = False


class JsonLogFormatter(logging.Formatter):
    """Structured JSON logs; high-cardinality ids live in the log body."""

    EXTRA_KEYS = (
        "run_id",
        "case_id",
        "trace_id",
        "domain",
        "agent",
        "tool_name",
        "event",
        "detail",
        "status",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in self.EXTRA_KEYS:
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_stdout_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if any(getattr(h, "_harness_json", False) for h in root.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    handler._harness_json = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _otlp_protocol() -> str:
    """Return the OTLP transport requested by ``OTEL_EXPORTER_OTLP_PROTOCOL``."""
    raw = os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf").strip().lower()
    if raw in {"http", "http/protobuf"}:
        return "http/protobuf"
    if raw in {"grpc", "grpcs"}:
        return "grpc"
    LOG.warning(
        "unsupported OTEL_EXPORTER_OTLP_PROTOCOL=%r; falling back to http/protobuf",
        raw,
        extra={"event": "otlp_protocol_fallback"},
    )
    return "http/protobuf"


def _exporter_classes(protocol: str) -> tuple[Any, Any, Any]:
    """Import the (span, metric, log) exporter classes for a protocol."""
    if protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.log_exporter import (
            OTLPLogExporter as GrpcLogExporter,
        )
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
            OTLPMetricExporter as GrpcMetricExporter,
        )
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter as GrpcSpanExporter,
        )

        return GrpcSpanExporter, GrpcMetricExporter, GrpcLogExporter
    from opentelemetry.exporter.otlp.proto.http.log_exporter import (
        OTLPLogExporter as HttpLogExporter,
    )
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
        OTLPMetricExporter as HttpMetricExporter,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter as HttpSpanExporter,
    )

    return HttpSpanExporter, HttpMetricExporter, HttpLogExporter


def _configure_exporters(service_name: str) -> tuple[Any, Any, Any]:
    """Build SDK providers; attach OTLP exporters only when an endpoint is set."""
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    endpoint = (os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip() or None
    protocol = _otlp_protocol()
    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": __version__,
            "deployment.environment": os.environ.get("DEPLOY_ENV", "local"),
        }
    )

    tracer_provider = TracerProvider(resource=resource)
    meter_provider = MeterProvider(resource=resource)
    logger_provider = LoggerProvider(resource=resource)

    if endpoint:
        base = endpoint.rstrip("/")
        try:
            span_exporter_cls, metric_exporter_cls, log_exporter_cls = _exporter_classes(protocol)
        except ImportError:
            LOG.warning(
                "OTLP %s exporter unavailable; falling back to http/protobuf",
                protocol,
                extra={"event": "otlp_protocol_fallback"},
            )
            protocol = "http/protobuf"
            span_exporter_cls, metric_exporter_cls, log_exporter_cls = _exporter_classes(protocol)

        if protocol == "grpc":
            if not base.startswith(("http://", "https://", "grpc://", "grpcs://")):
                base = f"http://{base}"
            trace_endpoint = metric_endpoint = log_endpoint = base
        else:
            trace_endpoint = f"{base}/v1/traces"
            metric_endpoint = f"{base}/v1/metrics"
            log_endpoint = f"{base}/v1/logs"

        tracer_provider.add_span_processor(
            BatchSpanProcessor(span_exporter_cls(endpoint=trace_endpoint))
        )
        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[
                PeriodicExportingMetricReader(
                    metric_exporter_cls(endpoint=metric_endpoint),
                    export_interval_millis=5000,
                )
            ],
        )
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(log_exporter_cls(endpoint=log_endpoint))
        )
        LOG.info(
            "OTLP export enabled",
            extra={"event": "otlp_enabled", "detail": f"{protocol} {base}"},
        )

    return tracer_provider, meter_provider, logger_provider


class _OtlpLogHandler(logging.Handler):
    """Bridge stdlib logging to OTLP log records (JSON body, trace-correlated)."""

    def __init__(self, logger_provider: Any) -> None:
        super().__init__(level=logging.INFO)
        self._logger = logger_provider.get_logger("eval-obs-harness.logs")
        self.setFormatter(JsonLogFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        try:
            body = self.format(record)
            attrs: dict[str, Any] = {"logger.name": record.name}
            for key in JsonLogFormatter.EXTRA_KEYS:
                value = getattr(record, key, None)
                if value is not None:
                    attrs[key] = str(value)
            self._logger.emit(
                severity_text=record.levelname,
                body=body,
                attributes=attrs,
                context=otel_context.get_current(),
            )
        except Exception:  # pragma: no cover - logging must never break requests
            pass


class Telemetry:
    """Thin façade over OTel so callers never touch backend SDKs."""

    def __init__(
        self,
        service_name: str = "eval-harness",
        *,
        tracer_provider: Any = None,
        meter_provider: Any = None,
    ) -> None:
        self.service_name = service_name
        self.tracer_provider, self.meter_provider, self.logger_provider = _configure_exporters(
            service_name
        )
        if tracer_provider is not None:
            self.tracer_provider = tracer_provider
        if meter_provider is not None:
            self.meter_provider = meter_provider
        self.tracer = self.tracer_provider.get_tracer(service_name)
        self.meter = self.meter_provider.get_meter(service_name)
        self.enabled = bool((os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip())

        self.tokens_counter: Counter = self.meter.create_counter(
            "eval_tokens_consumed_total", description="Tokens consumed per run"
        )
        self.rate_limit_wait: Histogram = self.meter.create_histogram(
            "eval_rate_limit_wait_seconds", description="Time blocked by RPM/TPM buckets"
        )
        self.retries_counter: Counter = self.meter.create_counter(
            "eval_429_retries_total", description="HTTP 429 retries"
        )
        self.overflow_counter: Counter = self.meter.create_counter(
            "eval_context_overflow_total", description="Cases skipped for context window overflow"
        )
        self.steps_histogram: Histogram = self.meter.create_histogram(
            "agent_steps_per_task", description="Agent steps (tool calls) per task"
        )
        self.tool_counter: Counter = self.meter.create_counter(
            "tool_calls_total", description="Tool calls by outcome"
        )
        self.tool_error_gauge: Any = self.meter.create_gauge(
            "tool_call_error_rate", description="Fraction of failed tool calls per run"
        )
        self.case_duration: Histogram = self.meter.create_histogram(
            "eval_case_duration_seconds", description="Per-case wall clock latency"
        )
        self.pass_rate_gauge: Any = self.meter.create_gauge(
            "eval_pass_rate", description="Run pass rate"
        )
        self.context_utilization: Histogram = self.meter.create_histogram(
            "eval_context_utilization", description="Estimated input tokens / context budget"
        )

    # ---- spans -----------------------------------------------------------
    @contextmanager
    def span(
        self, name: str, attributes: dict[str, Any] | None = None, kind: Any = None
    ) -> Iterator[Span]:
        kwargs: dict[str, Any] = {"attributes": attributes or {}}
        if kind is not None:
            kwargs["kind"] = kind
        with self.tracer.start_as_current_span(name, **kwargs) as span:
            yield span

    def inject(self, headers: dict[str, str]) -> dict[str, str]:
        propagate.inject(headers)
        return headers

    def attach(self, headers: dict[str, str]) -> Context:
        return propagate.extract(headers)

    @contextmanager
    def use_remote_context(self, headers: dict[str, str]) -> Iterator[None]:
        """Continue an inbound W3C trace (the runner sends ``traceparent``)."""
        token = otel_context.attach(propagate.extract(headers))
        try:
            yield
        finally:
            otel_context.detach(token)

    def current_trace_id(self) -> str | None:
        ctx = trace.get_current_span().get_span_context()
        if not ctx.is_valid:
            return None
        return format(ctx.trace_id, "032x")

    # ---- metrics ---------------------------------------------------------
    def record_tokens(
        self, agent: str, domain: str, model: str, kind: str, count: int
    ) -> None:
        if count <= 0:
            return
        self.tokens_counter.add(
            count, {"agent": agent, "domain": domain, "model": model, "kind": kind}
        )

    def record_rate_limit_wait(self, agent: str, seconds: float) -> None:
        if seconds > 0:
            self.rate_limit_wait.record(seconds, {"agent": agent})

    def record_429(self, agent: str, status: str = "retry") -> None:
        self.retries_counter.add(1, {"agent": agent, "status": status})

    def record_overflow(self, agent: str, domain: str) -> None:
        self.overflow_counter.add(1, {"agent": agent, "domain": domain})

    def record_steps(self, agent: str, domain: str, steps: int) -> None:
        self.steps_histogram.record(steps, {"agent": agent, "domain": domain})

    def record_tool_call(self, agent: str, tool_name: str, status: str) -> None:
        self.tool_counter.add(1, {"agent": agent, "tool_name": tool_name, "status": status})

    def record_tool_error_rate(self, agent: str, rate: float) -> None:
        self.tool_error_gauge.set(rate, {"agent": agent})

    def record_case_duration(self, agent: str, domain: str, status: str, seconds: float) -> None:
        self.case_duration.record(seconds, {"agent": agent, "domain": domain, "status": status})

    def record_pass_rate(self, agent: str, rate: float) -> None:
        self.pass_rate_gauge.set(rate, {"agent": agent})

    def record_context_utilization(self, agent: str, domain: str, ratio: float) -> None:
        self.context_utilization.record(ratio, {"agent": agent, "domain": domain})

    def shutdown(self) -> None:
        for provider in (self.tracer_provider, self.meter_provider, self.logger_provider):
            if provider is None:
                continue
            try:
                provider.shutdown()
            except Exception:  # pragma: no cover
                LOG.debug("telemetry provider shutdown failed", exc_info=True)


def setup_telemetry(service_name: str = "eval-harness") -> Telemetry:
    """Configure process-wide providers once and return a per-service façade."""
    global _CONFIGURED
    configure_stdout_logging()
    telemetry = Telemetry(service_name)
    if not _CONFIGURED:
        trace.set_tracer_provider(telemetry.tracer_provider)
        metrics.set_meter_provider(telemetry.meter_provider)
        _CONFIGURED = True
        logging.getLogger().addHandler(_OtlpLogHandler(telemetry.logger_provider))
    return telemetry
