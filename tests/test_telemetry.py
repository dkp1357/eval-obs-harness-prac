from __future__ import annotations

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from eval_obs_harness.telemetry import Telemetry

LOW_CARDINALITY = {"agent", "domain", "model", "tool_name", "status", "kind"}
TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def test_inbound_traceparent_is_continued() -> None:
    telemetry = Telemetry("trace-test")
    exporter = InMemorySpanExporter()
    telemetry.tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))

    with (
        telemetry.use_remote_context({"traceparent": TRACEPARENT}),
        telemetry.span("agent_request"),
        telemetry.span("tool_call", {"tool_name": "search_kb"}),
    ):
        trace_id = telemetry.current_trace_id()

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert spans["agent_request"].context.trace_id == 0x4BF92F3577B34DA6A3CE929D0E0E4736
    assert spans["agent_request"].parent.span_id == 0x00F067AA0BA902B7
    assert spans["tool_call"].parent.span_id == spans["agent_request"].context.span_id
    assert trace_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert spans["tool_call"].attributes["tool_name"] == "search_kb"


def test_metrics_carry_only_low_cardinality_labels() -> None:
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    telemetry = Telemetry("metrics-test", meter_provider=provider)

    telemetry.record_tokens("demo-agent", "techqa", "llama", "input", 50)
    telemetry.record_429("demo-agent")
    telemetry.record_overflow("demo-agent", "sre")
    telemetry.record_steps("demo-agent", "sre", 2)
    telemetry.record_tool_call("demo-agent", "search_kb", "ok")
    telemetry.record_tool_call("demo-agent", "fetch_service_logs", "error")
    telemetry.record_tool_error_rate("demo-agent", 0.25)
    telemetry.record_pass_rate("demo-agent", 0.75)
    telemetry.record_case_duration("demo-agent", "sre", "passed", 1.2)
    telemetry.record_rate_limit_wait("demo-agent", 0.5)
    telemetry.record_context_utilization("demo-agent", "sre", 0.4)

    data = reader.get_metrics_data()
    assert data is not None
    metrics: dict[str, list] = {}
    for resource_metric in data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                metrics.setdefault(metric.name, []).extend(metric.data.data_points)
    assert "eval_tokens_consumed_total" in metrics
    assert "eval_429_retries_total" in metrics
    assert "eval_context_overflow_total" in metrics
    assert "eval_pass_rate" in metrics
    assert "tool_call_error_rate" in metrics
    for name, points in metrics.items():
        for point in points:
            keys = set(point.attributes.keys())
            assert keys <= LOW_CARDINALITY, f"{name} has high-cardinality label(s): {keys}"
            lowered = {key.lower() for key in keys}
            for forbidden in ("run_id", "case_id", "trace_id"):
                assert forbidden not in lowered


def test_telemetry_is_disabled_without_endpoint(monkeypatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    telemetry = Telemetry("offline-test")
    assert telemetry.enabled is False
    with telemetry.span("noop"):
        assert telemetry.current_trace_id() is not None
    telemetry.shutdown()


def test_otlp_protocol_selection(monkeypatch) -> None:
    from eval_obs_harness.telemetry import _otlp_protocol

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
    assert _otlp_protocol() == "grpc"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    assert _otlp_protocol() == "http/protobuf"
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_PROTOCOL", raising=False)
    assert _otlp_protocol() == "http/protobuf"
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "bogus")
    assert _otlp_protocol() == "http/protobuf"


def test_otlp_exporter_classes_match_protocol() -> None:
    from eval_obs_harness.telemetry import _exporter_classes

    grpc_classes = _exporter_classes("grpc")
    assert all(".proto.grpc." in cls.__module__ for cls in grpc_classes)
    http_classes = _exporter_classes("http/protobuf")
    assert all(".proto.http." in cls.__module__ for cls in http_classes)
