import json
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.services.telemetry import RequestRecord, Telemetry, _resource


def _event(**chunk: Any) -> bytes:
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _delta(**delta: Any) -> bytes:
    return _event(choices=[{"index": 0, "delta": delta}])


def _record(times: list[float]) -> RequestRecord:
    return RequestRecord(clock=lambda: times.pop(0))


@pytest.mark.parametrize(
    "event",
    [
        _delta(content="Hi"),
        _delta(reasoning="Hm"),
        _delta(reasoning_content="Hm"),
        _delta(tool_calls=[{"index": 0}]),
        _event(choices=[{"index": 0, "text": "Hi"}]),
    ],
)
def test_the_first_token_is_the_first_thing_produced(event: bytes) -> None:
    record = _record([10.0, 10.5])

    record.event(_delta(role="assistant", content=""))
    record.event(b": keep-alive\n\n")
    record.event(event)
    record.event(event)

    assert record.ttft == 0.5


def test_counts_are_read_under_either_name_and_kept() -> None:
    record = _record([0.0])

    record.usage({"input_tokens": 7, "output_tokens": 1})
    record.usage(None)
    record.usage({"prompt_tokens": 9, "completion_tokens": None})

    assert (record.prompt_tokens, record.completion_tokens) == (9, 1)


def test_a_stream_that_breaks_off_is_a_failure() -> None:
    record = _record([0.0])

    record.event(_event(error={"message": "gone"}))
    record.event(b"data: [DONE]\n\n")
    record.event(b'data: "not a chunk"\n\n')

    assert record.error == "api_error"


@pytest.mark.parametrize(
    ("variables", "exports"),
    [
        ({}, False),
        ({"OTEL_EXPORTER_OTLP_ENDPOINT": ""}, False),
        ({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:6006"}, True),
        ({"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:6006/v1/traces"}, True),
    ],
)
def test_spans_are_exported_only_to_a_configured_endpoint(
    monkeypatch: pytest.MonkeyPatch, variables: dict[str, str], exports: bool
) -> None:
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    telemetry = Telemetry.from_env()
    record = telemetry.start("POST", "/v1/chat/completions", {})

    assert record.span.is_recording() is exports
    assert record.capture is False


@pytest.mark.parametrize(("value", "captured"), [("true", True), ("TRUE", True), ("1", False)])
def test_content_needs_to_be_asked_for_by_name(
    monkeypatch: pytest.MonkeyPatch, value: str, captured: bool
) -> None:
    monkeypatch.setenv("GATEWAY_TRACE_CONTENT", value)

    assert Telemetry.from_env().trace_content is captured


def test_recorded_content_has_a_limit() -> None:
    exporter = InMemorySpanExporter()
    telemetry = Telemetry(exporter, batch=False, trace_content=True)
    record = telemetry.start("POST", "/chat/completions", {})

    record.content("input", "x" * 100_000)
    record.event(_delta(content="y" * 100_000))
    record.event(_delta(content="more"))
    telemetry.finish(record, 200, ended=record.started)

    attributes = dict(exporter.get_finished_spans()[0].attributes or {})
    assert len(str(attributes["input.value"])) == 64_000
    assert str(attributes["output.value"]) == "y" * 64_000


def test_the_environments_names_win(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _resource().attributes["service.name"] == "aie-local-llm-gateway"
    assert _resource().attributes["openinference.project.name"] == "aie-local-llm"

    monkeypatch.setenv("OTEL_SERVICE_NAME", "mine")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "openinference.project.name=other")

    assert _resource().attributes["service.name"] == "mine"
    assert _resource().attributes["openinference.project.name"] == "other"
