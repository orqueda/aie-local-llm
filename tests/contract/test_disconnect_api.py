"""A client that leaves before its answer is ready: the request to the model server is cancelled."""

import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.api.deps import get_parse_guard, get_proxy
from app.core.catalogue import ParseLimits, RateLimit
from app.main import app
from app.services.auth import digest
from app.services.parse_guards import ParseGuard
from app.services.rate_limiter import RateLimiter
from app.services.reverse_proxy import Proxy
from app.services.telemetry import Telemetry
from tests.conftest import PNG_BASE64

CHAT = {"model": "small", "messages": [{"role": "user", "content": "hi"}]}
PARSE = {"model": "parser", "image_base64": PNG_BASE64}


def _leave_while_the_model_works(
    path: str, body: dict[str, Any], *, key: str = ""
) -> tuple[list[Any], int]:
    """Call the gateway as a client that goes once its request has reached the model server.

    Returns what the gateway sent back and how many requests to the server were cancelled.
    """
    headers = [(b"host", b"127.0.0.1:9100"), (b"content-type", b"application/json")]
    if key:
        headers.append((b"authorization", f"Bearer {key}".encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "server": ("127.0.0.1", 9100),
        "client": ("127.0.0.1", 50000),
    }
    messages = [{"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}]
    sent: list[Any] = []
    cancelled = 0

    async def call() -> None:
        arrived = asyncio.Event()

        async def never_answers(request: httpx.Request) -> httpx.Response:
            nonlocal cancelled
            arrived.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled += 1
                raise
            raise AssertionError("unreachable")

        async def receive() -> dict[str, Any]:
            if messages:
                return messages.pop()
            await arrived.wait()
            return {"type": "http.disconnect"}

        async def send(message: Any) -> None:
            sent.append(message)

        proxy = Proxy(httpx.AsyncClient(transport=httpx.MockTransport(never_answers)))
        before = app.dependency_overrides[get_proxy]
        app.dependency_overrides[get_proxy] = lambda: proxy
        try:
            async with asyncio.timeout(5):
                await app(scope, receive, send)
        finally:
            app.dependency_overrides[get_proxy] = before

    asyncio.run(call())
    return sent, cancelled


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", CHAT),
        # Before the server has answered at all, a stream is no different.
        ("/v1/chat/completions", CHAT | {"stream": True}),
        ("/v1/completions", {"model": "small", "prompt": "hi"}),
        ("/v1/embeddings", {"model": "embedder", "input": "hi"}),
        ("/v1/rerank", {"model": "ranker", "query": "q", "documents": ["1.0"]}),
        ("/v1/systemone", {"model": "decider", "state": "s", "questions": {"q": {}}}),
        ("/v1/parse", PARSE),
        (
            "/v1/chat/completions",
            {"model": "parser", "messages": [{"role": "user", "content": "read"}]},
        ),
    ],
)
def test_the_request_to_the_server_is_cancelled(
    client: TestClient, path: str, body: dict[str, Any]
) -> None:
    sent, cancelled = _leave_while_the_model_works(path, body)

    assert cancelled == 1
    assert sent == []  # there is no one to answer


def test_what_the_request_held_is_given_back(client: TestClient) -> None:
    guard = ParseGuard(ParseLimits(max_concurrent=1, max_waiting=0), available_gib=lambda: 100.0)
    app.dependency_overrides[get_parse_guard] = lambda: guard

    _leave_while_the_model_works("/v1/parse", PARSE)

    assert client.post("/v1/parse", json=PARSE).status_code == 200  # the one slot is free


def test_it_is_counted_and_traced_as_left(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", f"user:{digest('a-key')}")
    limiter = RateLimiter({"user": RateLimit(tokens_per_minute=10_000)}, lambda: 0.0)
    monkeypatch.setattr(app.state, "limiter", limiter)
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(app.state, "telemetry", Telemetry(exporter, batch=False))

    _leave_while_the_model_works("/v1/chat/completions", CHAT, key="a-key")

    bucket = limiter._buckets["user"].tokens
    assert bucket and bucket.remaining == 10_000 - 2  # the prompt, as estimated
    (span,) = exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert attributes["gateway.client_disconnected"] is True
    assert attributes["http.response.status_code"] == 499
