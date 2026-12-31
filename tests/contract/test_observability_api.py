"""Traces and metrics as a client's requests produce them; no collector or server is needed."""

import asyncio
import base64
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prometheus_client.parser import text_string_to_metric_families

from app.api.middleware import GatewayMiddleware
from app.core.catalogue import RateLimit
from app.main import app
from app.services.auth import Access, digest
from app.services.host_metrics import MemoryMetrics, Sample
from app.services.rate_limiter import RateLimiter
from app.services.telemetry import Telemetry
from tests.conftest import BASE_URL, Servers
from tests.conftest import PNG_BASE64 as PNG

CHAT = {"model": "chat-main", "messages": [{"role": "user", "content": "private question"}]}
RERANK = {"model": "ranker", "query": "q", "documents": ["0.5", "2.0"]}
DECIDE = {
    "model": "kev-latest",
    "state": "private state",
    "questions": {"q": {"type": "noul", "instructions": "?"}},
}


class Traced:
    def __init__(self, *, content: bool = False) -> None:
        self.exporter = InMemorySpanExporter()
        self.telemetry = Telemetry(self.exporter, batch=False, trace_content=content)

    @property
    def spans(self) -> tuple[ReadableSpan, ...]:
        return self.exporter.get_finished_spans()

    @property
    def span(self) -> ReadableSpan:
        assert len(self.spans) == 1
        return self.spans[0]

    @property
    def attributes(self) -> dict[str, Any]:
        return dict(self.span.attributes or {})


def _use(traced: Traced) -> Iterator[Traced]:
    before = app.state.telemetry
    app.state.telemetry = traced.telemetry
    try:
        yield traced
    finally:
        app.state.telemetry = before


@pytest.fixture
def traced() -> Iterator[Traced]:
    yield from _use(Traced())


@pytest.fixture
def traced_content() -> Iterator[Traced]:
    yield from _use(Traced(content=True))


def samples(client: TestClient) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Every sample of ``/metrics``, by name and labels."""
    text = client.get("/metrics").text
    return {
        (s.name, tuple(sorted(s.labels.items()))): s.value
        for family in text_string_to_metric_families(text)
        for s in family.samples
    }


def sample(client: TestClient, name: str, **labels: str) -> float:
    return samples(client).get((name, tuple(sorted(labels.items()))), 0.0)


@pytest.mark.parametrize(
    ("path", "body", "name", "kind", "entry", "tokens"),
    [
        ("/v1/chat/completions", CHAT, "chat", "LLM", "small", (3, 2)),
        (
            "/v1/completions",
            {"model": "small", "prompt": "hi"},
            "completions",
            "LLM",
            "small",
            (3, 2),
        ),
        (
            "/v1/embeddings",
            {"model": "embedder", "input": "hi"},
            "embeddings",
            "EMBEDDING",
            "embedder",
            (3, None),
        ),
        ("/v1/rerank", RERANK, "rerank", "RERANKER", "ranker", (8, None)),
        ("/v1/systemone", DECIDE, "systemone", "EVALUATOR", "decider", (None, None)),
        (
            "/v1/parse",
            {"model": "parser", "image_base64": PNG},
            "parse",
            "TOOL",
            "parser",
            (None, None),
        ),
    ],
)
def test_one_span_for_each_request_to_a_model(
    client: TestClient,
    traced: Traced,
    path: str,
    body: dict[str, Any],
    name: str,
    kind: str,
    entry: str,
    tokens: tuple[int | None, int | None],
) -> None:
    response = client.post(path, json=body)

    assert response.status_code == 200
    attributes = traced.attributes
    assert traced.span.name == name
    assert traced.span.status.status_code is StatusCode.OK
    assert attributes["openinference.span.kind"] == kind
    assert attributes["gateway.model"] == entry
    assert attributes["gateway.requested_model"] == body["model"]
    assert attributes["gateway.request_id"] == response.headers["x-request-id"]
    assert attributes["http.response.status_code"] == 200
    assert attributes.get("llm.token_count.prompt") == tokens[0]
    assert attributes.get("llm.token_count.completion") == tokens[1]
    assert "input.value" not in attributes and "output.value" not in attributes
    assert "private" not in json.dumps(attributes)


def test_the_model_id_is_named_as_its_kind_expects(client: TestClient, traced: Traced) -> None:
    client.post("/v1/embeddings", json={"model": "embedder", "input": "hi"})

    assert traced.attributes["embedding.model_name"] == "org/embedder"


def test_a_parsed_file_is_described(client: TestClient, traced: Traced) -> None:
    image = base64.b64decode(PNG)

    client.post("/v1/parse", data={"model": "parser"}, files={"file": ("page.png", image)})

    attributes = traced.attributes
    assert attributes["parse.file.name"] == "page.png"
    assert attributes["parse.file.type"] == "image/png"
    assert attributes["parse.file.size"] == len(image)


def test_the_callers_headers_describe_the_span(client: TestClient, traced: Traced) -> None:
    headers = {"X-Session-Id": "run-7", "X-Trace-Name": "triage", "X-Agent-Step": "2"}

    client.post("/v1/chat/completions", json=CHAT, headers=headers)

    assert traced.span.name == "triage"
    assert traced.attributes["session.id"] == "run-7"
    assert traced.attributes["agent.step"] == "2"


def test_calls_with_one_traceparent_nest_in_one_trace(client: TestClient, traced: Traced) -> None:
    trace_id, parent_id = "0af7651916cd43dd8448eb211c80319c", "b7ad6b7169203331"
    headers = {"traceparent": f"00-{trace_id}-{parent_id}-01"}

    client.post("/v1/embeddings", json={"model": "embedder", "input": "hi"}, headers=headers)
    client.post("/v1/chat/completions", json=CHAT, headers=headers)

    assert len(traced.spans) == 2
    for span in traced.spans:
        assert span.context is not None and span.parent is not None
        assert f"{span.context.trace_id:032x}" == trace_id
        assert f"{span.parent.span_id:016x}" == parent_id


@pytest.mark.parametrize("asked", [False, True])
def test_a_stream_is_timed_and_counted(client: TestClient, traced: Traced, asked: bool) -> None:
    body: dict[str, Any] = CHAT | {"stream": True}
    if asked:
        body["stream_options"] = {"include_usage": True}

    response = client.post("/v1/chat/completions", json=body)

    assert response.text.rstrip().endswith("data: [DONE]")
    assert ('"usage"' in response.text) is asked
    attributes = traced.attributes
    assert attributes["gateway.ttft_ms"] >= 0
    assert attributes["llm.token_count.total"] == 5
    assert "gateway.client_disconnected" not in attributes
    assert sample(client, "gateway_ttft_seconds_count", model="small", role="chat") == 1
    for kind, count in (("prompt", 3), ("completion", 2)):
        labels = {"model": "small", "role": "chat", "type": kind}
        assert sample(client, "gateway_tokens_total", **labels) == count


def test_content_is_recorded_when_asked_for(client: TestClient, traced_content: Traced) -> None:
    client.post("/v1/chat/completions", json=CHAT)

    attributes = traced_content.attributes
    assert "private question" in attributes["input.value"]
    assert "hello back" in attributes["output.value"]


def test_streamed_content_is_put_back_together(client: TestClient, traced_content: Traced) -> None:
    client.post("/v1/chat/completions", json=CHAT | {"stream": True})

    assert traced_content.attributes["output.value"] == "hello stream"


def test_an_inline_image_is_left_out_of_recorded_content(
    client: TestClient, traced_content: Traced
) -> None:
    content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}]
    body = {"model": "small", "messages": [{"role": "user", "content": content}]}

    client.post("/v1/chat/completions", json=body)

    recorded = traced_content.attributes["input.value"]
    assert PNG not in recorded and "data URL" in recorded


def test_a_parsed_page_is_recorded_without_its_image(
    client: TestClient, traced_content: Traced
) -> None:
    client.post("/v1/parse", json={"model": "parser", "image_base64": PNG})

    attributes = traced_content.attributes
    assert "input.value" not in attributes
    assert "Body." in attributes["output.value"]


def test_a_rerank_records_its_ranking(client: TestClient, traced_content: Traced) -> None:
    client.post("/v1/rerank", json=RERANK | {"top_n": 1})

    attributes = traced_content.attributes
    assert attributes["gateway.documents"] == 2
    assert attributes["reranker.top_k"] == 1
    assert json.loads(attributes["output.value"])[0]["index"] == 1


def test_a_failure_marks_the_span(client: TestClient, traced: Traced) -> None:
    client.post("/v1/chat/completions", json=CHAT | {"model": "nothing"})

    assert traced.span.status.status_code is StatusCode.ERROR
    assert traced.attributes["error.type"] == "model_not_found"
    assert traced.attributes["http.response.status_code"] == 404
    assert traced.attributes["gateway.requested_model"] == "nothing"
    labels = {"endpoint": "chat", "role": "chat", "status": "404"}
    assert sample(client, "gateway_requests_total", **labels) == 1


def test_a_servers_message_is_not_traced(client: TestClient, traced: Traced, servers: Any) -> None:
    servers.replies = [httpx.Response(400, json={"error": {"message": "bad: private question"}})]

    response = client.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 400
    assert traced.span.status.status_code is StatusCode.ERROR
    assert traced.span.status.description is None
    assert not traced.span.events
    assert "private" not in json.dumps(traced.attributes)


def test_requests_and_their_duration_are_counted(client: TestClient, traced: Traced) -> None:
    client.post("/v1/embeddings", json={"model": "embedder", "input": "hi"})
    client.post("/embeddings", json={"model": "embedder", "input": "hi"})

    labels = {"endpoint": "embeddings", "role": "embed", "status": "200"}
    assert sample(client, "gateway_requests_total", **labels) == 2
    assert sample(client, "gateway_request_duration_seconds_count", **labels) == 2


def test_requests_that_reach_no_model_are_neither_traced_nor_counted(
    client: TestClient, traced: Traced
) -> None:
    for path in ("/health", "/v1/models", "/metrics", "/nothing"):
        client.get(path)

    assert traced.spans == ()
    assert not [name for name, _ in samples(client) if name == "gateway_requests_total"]


def test_metrics_need_the_key(
    client: TestClient, traced: Traced, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "a-test-key")

    assert client.get("/metrics").status_code == 401
    allowed = client.get("/metrics", headers={"Authorization": "Bearer a-test-key"})
    assert allowed.status_code == 200
    assert allowed.headers["content-type"].startswith("text/plain")


def test_a_client_that_leaves_ends_its_span() -> None:
    """The response was started and never finished, as when a stream is cancelled."""
    traced = Traced()

    async def cut_off(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: {}\n\n", "more_body": True})

    async def nothing(*args: Any) -> Any:
        return None

    state = {"telemetry": traced.telemetry, "access": Access(), "limiter": RateLimiter()}
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"host", b"127.0.0.1:9100")],
        "app": type(
            "App",
            (),
            {"state": type("State", (), state)},
        ),
    }
    asyncio.run(GatewayMiddleware(cut_off)(scope, nothing, nothing))

    assert traced.attributes["gateway.client_disconnected"] is True
    assert traced.attributes["http.response.status_code"] == 200


def test_the_span_names_the_key_and_says_when_it_was_throttled(
    client: TestClient, traced: Traced, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", f"ingest:{digest('a-key')}")
    limits = {"ingest": RateLimit(tokens_per_minute=10)}
    monkeypatch.setattr(app.state, "limiter", RateLimiter(limits, lambda: 0.0))
    headers = {"Authorization": "Bearer a-key"}
    long = CHAT | {"max_tokens": 10}

    assert client.post("/v1/chat/completions", json=long, headers=headers).status_code == 200
    assert client.post("/v1/chat/completions", json=long, headers=headers).status_code == 429

    served, refused = (dict(span.attributes or {}) for span in traced.spans)
    assert served["enduser.id"] == refused["enduser.id"] == "ingest"
    assert "gateway.throttled" not in served
    assert refused["gateway.throttled"] is True
    assert refused["error.type"] == "rate_limit_exceeded"
    assert refused["http.response.status_code"] == 429


def test_a_request_refused_for_their_number_is_traced_and_counted(
    client: TestClient, traced: Traced, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", f"ingest:{digest('a-key')}")
    limits = {"ingest": RateLimit(requests_per_minute=1)}
    monkeypatch.setattr(app.state, "limiter", RateLimiter(limits, lambda: 0.0))
    headers = {"Authorization": "Bearer a-key"}
    for _ in range(2):
        client.post("/v1/chat/completions", json=CHAT, headers=headers)

    attributes = dict(traced.spans[-1].attributes or {})
    assert attributes["gateway.throttled"] is True
    counted = traced.telemetry.registry.get_sample_value(
        "gateway_requests_total", {"endpoint": "chat", "role": "chat", "status": "429"}
    )
    assert counted == 1


def test_a_parsed_page_is_counted_on_its_span(client: TestClient, traced: Traced) -> None:
    client.post("/v1/parse", json={"model": "parser", "image_base64": PNG})
    assert traced.attributes["parse.pages"] == 1


INCOMING = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", CHAT),
        ("/v1/chat/completions", CHAT | {"stream": True}),
        ("/v1/rerank", RERANK),
        ("/v1/parse", {"model": "parser", "image_base64": PNG}),
    ],
)
def test_the_model_server_joins_the_trace(
    client: TestClient, traced: Traced, servers: Servers, path: str, body: dict[str, Any]
) -> None:
    client.post(path, json=body, headers={"traceparent": INCOMING})

    context = traced.span.context
    assert context
    expected = f"00-{'a' * 32}-{context.span_id:016x}-01"
    assert servers.headers
    assert {sent.get("traceparent") for sent in servers.headers} == {expected}


def test_without_an_exporter_the_callers_traceparent_is_passed_on(
    client: TestClient, servers: Servers
) -> None:
    client.post("/v1/chat/completions", json=CHAT, headers={"traceparent": INCOMING})
    client.post("/v1/chat/completions", json=CHAT)

    first, second = servers.headers
    assert first["traceparent"] == INCOMING
    assert "traceparent" not in second


def test_startup_reads_the_environment_and_leaves_the_frameworks_telemetry_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opentelemetry import trace

    reading = Sample(2.0, 4.0, {("small", "VLLM::EngineCore"): 1.0})
    monkeypatch.setattr("app.main.MemoryMetrics", lambda: MemoryMetrics(lambda: reading))
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
    unconfigured = app.state.telemetry
    provider = trace.get_tracer_provider()

    with TestClient(app, base_url=BASE_URL) as running:
        assert app.state.telemetry is not unconfigured
        for _ in range(100):
            if sample(running, "host_memory_total_bytes"):
                break
        assert sample(running, "host_memory_available_bytes") == 2.0
        labels = {"model": "small", "process_name": "VLLM::EngineCore"}
        assert sample(running, "gpu_process_memory_bytes", **labels) == 1.0

    assert app.state.telemetry is unconfigured
    assert trace.get_tracer_provider() is provider  # nothing set a global one


# --------------------------------------------------------------------------------------------
# A model server's metrics, passed on
# --------------------------------------------------------------------------------------------

METRICS = b"vllm:num_requests_running 1.0\n"


def test_a_model_servers_metrics_are_passed_on(
    client: TestClient, servers: Servers, starting: set[str]
) -> None:
    starting.add("idle")
    servers.replies.append(
        httpx.Response(200, content=METRICS, headers={"content-type": "text/plain; version=0.0.4"})
    )

    response = client.get("/metrics/idle")

    assert response.status_code == 200 and response.content == METRICS
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert servers.requests[-1][0] == "http://127.0.0.1:8999/metrics"


def test_metrics_of_a_model_that_is_not_there(
    client: TestClient, servers: Servers, starting: set[str]
) -> None:
    assert client.get("/metrics/idle").status_code == 503
    # "small" runs elsewhere, and its server is not this gateway's to pass on.
    for name in ("small", "unknown"):
        assert client.get(f"/metrics/{name}").status_code == 404
    starting.add("idle")
    for reply in (httpx.Response(404), httpx.ConnectError("gone")):
        servers.replies.append(reply)
        assert client.get("/metrics/idle").status_code == 502


@pytest.mark.parametrize("scope", ["metrics", "infer"])
def test_the_metrics_of_a_model_need_a_key(
    client: TestClient,
    servers: Servers,
    starting: set[str],
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
) -> None:
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", f"reader:{digest('secret')}:{scope}")
    starting.add("idle")
    servers.replies.append(httpx.Response(200, content=METRICS))

    assert client.get("/metrics/idle").status_code == 401
    headers = {"Authorization": "Bearer secret"}
    assert client.get("/metrics/idle", headers=headers).status_code == 200
