"""One trace span and one set of metric samples for each request to a model.

A request's ``RequestRecord`` is filled in while it is served and written out when its response
ends, whether that is after the last chunk or because the client left.

Spans follow the OpenInference conventions and are exported over OTLP/HTTP when an endpoint is set
with the standard ``OTEL_EXPORTER_OTLP_*`` variables. What was sent and answered is recorded only
when ``GATEWAY_TRACE_CONTENT`` is true.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import (
    INVALID_SPAN,
    NoOpTracer,
    Span,
    StatusCode,
    Tracer,
    set_span_in_context,
)
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import CollectorRegistry, Counter, Histogram, ProcessCollector

from app.services.reverse_proxy import event_data


@dataclass(frozen=True)
class Endpoint:
    name: str
    kind: str
    """The OpenInference span kind."""
    role: str


# The requests that are traced and counted: the ones for a model. Paths are given without /v1.
ENDPOINTS = {
    "/chat/completions": Endpoint("chat", "LLM", "chat"),
    "/completions": Endpoint("completions", "LLM", "chat"),
    "/systemone": Endpoint("systemone", "EVALUATOR", "decision"),
    "/embeddings": Endpoint("embeddings", "EMBEDDING", "embed"),
    "/rerank": Endpoint("rerank", "RERANKER", "rerank"),
    "/parse": Endpoint("parse", "TOOL", "parse"),
    "/ocr": Endpoint("parse", "TOOL", "parse"),
}
_MODEL_KEYS = {"EMBEDDING": "embedding.model_name", "RERANKER": "reranker.model_name"}
# Request headers that describe the caller's run.
_HEADERS = {"x-session-id": "session.id", "x-agent-step": "agent.step"}
_MAX_HEADER = 256
_MAX_CONTENT = 64_000

_DURATION_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)
_TTFT_BUCKETS = (0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


def _without_data_urls(value: Any) -> Any:
    """Images sent inline would fill a trace with base64."""
    if isinstance(value, dict):
        return {key: _without_data_urls(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_data_urls(item) for item in value]
    if isinstance(value, str) and value.startswith("data:"):
        return f"<data URL, {len(value)} characters>"
    return value


def _count(usage: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int):
            return value
    return None


class RequestRecord:
    """What is known about one request. Without an endpoint it records nothing."""

    def __init__(
        self,
        endpoint: Endpoint | None = None,
        span: Span = INVALID_SPAN,
        *,
        trace_content: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.endpoint = endpoint
        self.span = span
        self.capture = trace_content and span.is_recording()
        self._clock = clock
        self.started = clock()
        self.first_token_at: float | None = None
        self.model: str | None = None
        """The catalogue entry that served."""
        self.role = endpoint.role if endpoint else ""
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None
        self.sent = False
        """A model server was given the request."""
        self.chunks = 0
        """Streamed events with a choice: about one token each."""
        self.error: str | None = None
        self._answer: list[str] = []
        self._answer_chars = 0

    def set(self, attributes: Mapping[str, str | int | float | bool]) -> None:
        self.span.set_attributes(attributes)

    @contextmanager
    def current(self) -> Iterator[None]:
        """Make this request's span the current one, so that model servers join its trace.

        Without an exporter this is the caller's own ``traceparent``, if one was sent.
        """
        token = otel_context.attach(set_span_in_context(self.span))
        try:
            yield
        finally:
            otel_context.detach(token)

    def requested(self, name: str) -> None:
        self.set({"gateway.requested_model": name[:_MAX_HEADER]})

    def served(self, entry: str, model_id: str, role: str) -> None:
        self.model, self.role = entry, role
        kind = self.endpoint.kind if self.endpoint else "LLM"
        self.set({"gateway.model": entry, _MODEL_KEYS.get(kind, "llm.model_name"): model_id})

    def usage(self, usage: Any) -> None:
        """Token counts, under either of the names servers use."""
        if not isinstance(usage, Mapping):
            return
        prompt = _count(usage, "prompt_tokens", "input_tokens")
        completion = _count(usage, "completion_tokens", "output_tokens")
        self.prompt_tokens = prompt if prompt is not None else self.prompt_tokens
        self.completion_tokens = completion if completion is not None else self.completion_tokens

    def failed(self, error_type: str) -> None:
        self.error = error_type

    def tokens_used(self, status: int | None, prompt_estimate: int) -> int:
        """What to count against the key's allowance once the response has ended.

        The server's own figures if it gave them. Otherwise nothing for a request that failed or
        never reached a model, and for one cut off part way, the prompt and what had been streamed.
        """
        if reported := (self.prompt_tokens or 0) + (self.completion_tokens or 0):
            return reported
        if not self.sent or (status is not None and status >= 400):
            return 0
        return prompt_estimate + self.chunks

    def content(self, side: str, value: Any) -> None:
        """Record the request (``input``) or the answer (``output``), if content is traced."""
        if not self.capture:
            return
        if isinstance(value, str):
            text, mime = value, "text/plain"
        else:
            text, mime = json.dumps(_without_data_urls(value), default=str), "application/json"
        self.set({f"{side}.value": text[:_MAX_CONTENT], f"{side}.mime_type": mime})

    def event(self, event: bytes) -> None:
        """Read one server-sent event: the first token, the token counts, the text."""
        if b'"choices"' in event:
            self.chunks += 1
        if (
            self.first_token_at is not None
            and not self.capture
            and b'"prompt_tokens"' not in event
            and b'"error"' not in event
        ):
            return
        try:
            chunk = json.loads(event_data(event))
        except ValueError:
            return  # a comment, or the closing [DONE]
        if not isinstance(chunk, dict):
            return
        self.usage(chunk.get("usage"))
        if chunk.get("error"):
            self.failed("api_error")
        choices = chunk.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            delta = delta if isinstance(delta, dict) else {}
            text = delta.get("content") or choice.get("text")
            produced = text or any(
                delta.get(key) for key in ("reasoning_content", "reasoning", "tool_calls")
            )
            if produced and self.first_token_at is None:
                self.first_token_at = self._clock()
            if self.capture and isinstance(text, str) and self._answer_chars < _MAX_CONTENT:
                self._answer.append(text)
                self._answer_chars += len(text)

    @property
    def ttft(self) -> float | None:
        """Seconds to the first token of a streamed answer."""
        return None if self.first_token_at is None else self.first_token_at - self.started

    def end(self, status: int, *, disconnected: bool) -> None:
        """Write the attributes gathered along the way and end the span."""
        if self._answer:
            self.content("output", "".join(self._answer))
        attributes: dict[str, str | int | float | bool] = {"http.response.status_code": status}
        counts = {"prompt": self.prompt_tokens, "completion": self.completion_tokens}
        known = {key: value for key, value in counts.items() if value is not None}
        for key, value in known.items():
            attributes[f"llm.token_count.{key}"] = value
        if known:
            attributes["llm.token_count.total"] = sum(known.values())
        if (ttft := self.ttft) is not None:
            attributes["gateway.ttft_ms"] = round(ttft * 1000, 1)
        if disconnected:
            attributes["gateway.client_disconnected"] = True
        if self.error:
            attributes["error.type"] = self.error
        if self.error == "rate_limit_exceeded":
            attributes["gateway.throttled"] = True
        self.set(attributes)
        # The error's type only: a server's message can quote what was sent.
        self.span.set_status(StatusCode.ERROR if status >= 400 or self.error else StatusCode.OK)
        self.span.end()


def _resource() -> Resource:
    """Names for the trace viewer, where the environment does not give its own."""
    given = os.environ.get("OTEL_RESOURCE_ATTRIBUTES", "")
    names = {
        "service.name": "aie-local-llm-gateway",
        "openinference.project.name": "aie-local-llm",
    }
    if os.environ.get("OTEL_SERVICE_NAME"):
        del names["service.name"]
    return Resource.create({k: v for k, v in names.items() if f"{k}=" not in given})


class Telemetry:
    """The gateway's tracer and its metrics. Without an exporter, only metrics are kept."""

    def __init__(
        self,
        exporter: SpanExporter | None = None,
        *,
        trace_content: bool = False,
        batch: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.trace_content = trace_content
        self._clock = clock
        self._provider: TracerProvider | None = None
        self._tracer: Tracer = NoOpTracer()
        if exporter is not None:
            processor: SpanProcessor = (
                BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
            )
            self._provider = TracerProvider(resource=_resource())
            self._provider.add_span_processor(processor)
            self._tracer = self._provider.get_tracer("aie-local-llm")

        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        by_request = ("endpoint", "role", "status")
        by_model = ("model", "role")
        self._requests = Counter(
            "gateway_requests", "Requests to a model.", by_request, registry=self.registry
        )
        self._duration = Histogram(
            "gateway_request_duration_seconds",
            "Time until the response ended.",
            by_request,
            buckets=_DURATION_BUCKETS,
            registry=self.registry,
        )
        self._ttft = Histogram(
            "gateway_ttft_seconds",
            "Time to the first token of a streamed answer.",
            by_model,
            buckets=_TTFT_BUCKETS,
            registry=self.registry,
        )
        self._tokens = Counter(
            "gateway_tokens",
            "Tokens the model servers reported.",
            (*by_model, "type"),
            registry=self.registry,
        )

    @classmethod
    def from_env(cls) -> Telemetry:
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.environ.get(
            "OTEL_EXPORTER_OTLP_ENDPOINT"
        )
        content = os.environ.get("GATEWAY_TRACE_CONTENT", "").strip().lower() == "true"
        # The exporter reads the endpoint, headers and timeout from the same variables.
        return cls(OTLPSpanExporter() if endpoint else None, trace_content=content)

    def start(self, method: str, path: str, headers: Mapping[str, str]) -> RequestRecord:
        """A record for this request; an empty one if it is not a request to a model."""
        endpoint = ENDPOINTS.get(path.removeprefix("/v1")) if method == "POST" else None
        if endpoint is None:
            return RequestRecord(clock=self._clock)
        parent = TraceContextTextMapPropagator().extract(dict(headers))
        name = headers.get("x-trace-name", "")[:_MAX_HEADER] or endpoint.name
        attributes = {"openinference.span.kind": endpoint.kind}
        for header, attribute in _HEADERS.items():
            if value := headers.get(header, "")[:_MAX_HEADER]:
                attributes[attribute] = value
        span = self._tracer.start_span(name, context=parent, attributes=attributes)
        return RequestRecord(endpoint, span, trace_content=self.trace_content, clock=self._clock)

    def finish(
        self, record: RequestRecord, status: int, *, ended: float, disconnected: bool = False
    ) -> None:
        if record.endpoint is None:
            return
        labels = (record.endpoint.name, record.role, str(status))
        self._requests.labels(*labels).inc()
        self._duration.labels(*labels).observe(max(0.0, ended - record.started))
        if record.model:
            if record.ttft is not None:
                self._ttft.labels(record.model, record.role).observe(record.ttft)
            counts = {"prompt": record.prompt_tokens, "completion": record.completion_tokens}
            for kind, count in counts.items():
                if count:
                    self._tokens.labels(record.model, record.role, kind).inc(count)
        record.end(status, disconnected=disconnected)

    def shutdown(self) -> None:
        """Send the spans still waiting."""
        if self._provider:
            self._provider.shutdown()
