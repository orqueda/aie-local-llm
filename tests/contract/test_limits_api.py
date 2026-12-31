"""Rate limits as a client meets them, and what is counted against them."""

import asyncio
import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from app.core.catalogue import Catalogue, RateLimit
from app.main import app
from app.services.auth import digest
from app.services.lifecycle import Lifecycle
from app.services.rate_limiter import IMAGE_TOKENS, RateLimiter
from tests.conftest import BASE_URL, Servers, make_catalogue

CHAT = {"model": "small", "messages": [{"role": "user", "content": "hi"}]}
CHAT_PROMPT = 2  # "user" and "hi", at four characters a token
USER = {"Authorization": "Bearer user-key"}
OTHER = {"Authorization": "Bearer other-key"}
PNG = "iVBORw0KGgo="


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = f"user:{digest('user-key')},other:{digest('other-key')}"
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", hashes)


@pytest.fixture
def limit(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> Iterator[Any]:
    """Give the key labelled ``user`` these limits."""

    def apply(requests: int | None = None, tokens: int | None = None) -> RateLimiter:
        rate = RateLimit(requests_per_minute=requests, tokens_per_minute=tokens)
        limiter = RateLimiter({"user": rate}, clock)
        monkeypatch.setattr(app.state, "limiter", limiter)
        return limiter

    yield apply


def left(limiter: RateLimiter) -> int:
    bucket = limiter._buckets["user"].tokens
    assert bucket
    return bucket.remaining


def chat(client: TestClient, headers: dict[str, str] = USER, **extra: Any) -> Any:
    return client.post("/v1/chat/completions", json=CHAT | extra, headers=headers)


def test_too_many_requests_are_refused_with_the_time_to_wait(
    client: TestClient, servers: Servers, clock: Clock, limit: Any
) -> None:
    limit(requests=2)
    assert chat(client).status_code == 200
    assert client.post("/chat/completions", json=CHAT, headers=USER).status_code == 200

    refused = chat(client)
    assert refused.status_code == 429
    assert refused.json()["error"]["type"] == "rate_limit_error"
    assert refused.json()["error"]["code"] == "rate_limit_exceeded"
    assert refused.headers["retry-after"] == "30"
    assert refused.headers["x-ratelimit-limit-requests"] == "2"
    assert refused.headers["x-ratelimit-remaining-requests"] == "0"
    assert "x-ratelimit-limit-tokens" not in refused.headers
    assert refused.headers["x-request-id"]
    # Refused before the body is read: what it holds is not looked at.
    garbled = client.post("/v1/parse", content=b"not json", headers=USER)
    assert garbled.status_code == 429
    assert len(servers.requests) == 2

    assert chat(client, OTHER).status_code == 200  # not listed: unlimited
    clock.now += 30
    assert chat(client).status_code == 200


def test_only_requests_to_a_model_are_counted(client: TestClient, limit: Any) -> None:
    limit(requests=1)
    for path in ("/v1/models", "/health", "/metrics", "/v1/model/info"):
        assert client.get(path, headers=USER).status_code == 200
    assert chat(client, {"Authorization": "Bearer wrong"}).status_code == 401
    assert chat(client).status_code == 200
    assert client.get("/v1/models", headers=USER).status_code == 200
    assert chat(client).status_code == 429


def test_a_root_path_does_not_get_past_the_limit(client: TestClient, limit: Any) -> None:
    limit(requests=1)
    proxied = TestClient(app, base_url=BASE_URL, root_path="/gateway")
    for expected in (200, 429):
        response = proxied.post("/gateway/v1/chat/completions", json=CHAT, headers=USER)
        assert response.status_code == expected


@pytest.mark.parametrize("stream", [False, True])
def test_the_servers_count_replaces_what_was_held(
    client: TestClient, limit: Any, stream: bool
) -> None:
    limiter = limit(tokens=10_000)
    response = chat(client, stream=stream, max_tokens=5000)
    assert response.status_code == 200
    assert "usage" not in response.text if stream else response.json()["usage"]
    assert left(limiter) == 9995  # 3 and 2, as reported


def test_too_many_tokens_are_refused_before_anything_is_sent(
    client: TestClient, servers: Servers, clock: Clock, limit: Any
) -> None:
    """With no ``max_tokens`` a request is expected to write a long answer."""
    limit(tokens=100)
    assert chat(client).status_code == 200  # the whole allowance, then 5 used
    sent = len(servers.requests)

    refused = chat(client)
    assert refused.status_code == 429
    assert refused.headers["retry-after"] == "3"
    assert refused.headers["x-ratelimit-limit-tokens"] == "100"
    assert refused.headers["x-ratelimit-remaining-tokens"] == "95"
    assert "tokens per minute" in refused.json()["error"]["message"]
    assert len(servers.requests) == sent
    assert chat(client, max_tokens=5).status_code == 200  # one that fits
    clock.now += 60
    assert chat(client).status_code == 200


@pytest.mark.parametrize(
    ("replies", "status"),
    [
        ([httpx.Response(400, json={"error": {"message": "too long"}})], 400),
        ([httpx.Response(500)] * 3, 502),
    ],
)
def test_a_request_that_fails_gives_its_tokens_back(
    client: TestClient, servers: Servers, limit: Any, replies: list[httpx.Response], status: int
) -> None:
    limiter = limit(tokens=10_000)
    for stream in (False, True):
        servers.replies = list(replies)
        assert chat(client, stream=stream).status_code == status
        assert left(limiter) == 10_000


def test_a_request_that_reaches_no_model_costs_no_tokens(client: TestClient, limit: Any) -> None:
    limiter = limit(tokens=10_000)
    assert chat(client, model="idle").status_code == 503
    assert chat(client, model="nothing").status_code == 404
    bad = {"model": "embedder", "input": "hi", "input_type": "other"}
    assert client.post("/v1/embeddings", json=bad, headers=USER).status_code == 400
    assert left(limiter) == 10_000


@pytest.mark.parametrize(
    ("path", "body", "used"),
    [
        ("/v1/completions", {"model": "small", "prompt": "hi"}, 5),
        ("/v1/embeddings", {"model": "embedder", "input": "hi"}, 3),
        ("/v1/rerank", {"model": "ranker", "query": "q", "documents": ["1.0", "2.0"]}, 8),
        # These servers report no count: the estimate of the prompt stands.
        ("/v1/systemone", {"model": "decider", "state": "1234", "questions": {"q": {}}}, 1),
    ],
)
def test_every_endpoint_counts(
    client: TestClient, limit: Any, path: str, body: dict[str, Any], used: int
) -> None:
    limiter = limit(tokens=10_000)
    assert client.post(path, json=body, headers=USER).status_code == 200
    assert left(limiter) == 10_000 - used


@pytest.mark.parametrize("path", ["/v1/parse", "/v1/ocr"])
def test_a_page_is_counted_for_its_image_and_prompt(
    client: TestClient, limit: Any, path: str
) -> None:
    limiter = limit(tokens=20_000)
    body = {"model": "parser", "image_base64": PNG}
    assert client.post(path, json=body, headers=USER).status_code == 200
    assert 20_000 - IMAGE_TOKENS - 100 < left(limiter) <= 20_000 - IMAGE_TOKENS

    limit(tokens=1)
    assert client.post(path, json=body, headers=USER).status_code == 200
    assert client.post(path, json=body, headers=USER).status_code == 429


def _leave_after_the_first_piece(body: dict[str, Any], spec_version: str) -> None:
    """Call the gateway as a client that is gone once the answer starts to arrive.

    Up to ASGI 2.3 the application is told by ``receive``; from 2.4 on, ``send`` fails.
    """
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"127.0.0.1:9100"),
            (b"authorization", b"Bearer user-key"),
            (b"content-type", b"application/json"),
        ],
        "server": ("127.0.0.1", 9100),
        "client": ("127.0.0.1", 50000),
    }
    messages = [{"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}]

    async def call() -> None:
        gone = asyncio.Event()

        async def receive() -> dict[str, Any]:
            if messages:
                return messages.pop()
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message: Any) -> None:
            if message["type"] != "http.response.body":
                return
            gone.set()
            if spec_version == "2.4":
                raise OSError("the client is gone")
            await asyncio.Event().wait()  # never taken: cancelled when the leaving is seen

        if spec_version == "2.4":
            with pytest.raises(ClientDisconnect):
                await app(scope, receive, send)
        else:
            await app(scope, receive, send)

    asyncio.run(call())


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_a_client_that_leaves_is_still_counted(
    client: TestClient, servers: Servers, limit: Any, spec_version: str
) -> None:
    limiter = limit(tokens=10_000)
    _leave_after_the_first_piece(CHAT | {"stream": True, "max_tokens": 5000}, spec_version)
    # The prompt and the one event that had been relayed; the server's count never arrived.
    assert left(limiter) == 10_000 - CHAT_PROMPT - 1
    assert servers.streams[0].closed


def test_startup_applies_the_limits_and_says_which_name_no_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    catalogue = make_catalogue()
    limits = {"user": RateLimit(requests_per_minute=1), "typo": RateLimit(tokens_per_minute=1)}
    gateway = catalogue.gateway.model_copy(update={"rate_limits": limits})
    configured: Catalogue = catalogue.model_copy(update={"gateway": gateway})
    monkeypatch.setattr("app.main.get_catalogue", lambda: configured)
    monkeypatch.setattr("app.main._lifecycle", Lifecycle)
    before = app.state.limiter

    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        with TestClient(app, base_url=BASE_URL):
            app.state.limiter.count_request("user")
            assert app.state.limiter is not before
    monkeypatch.setattr(app.state, "limiter", before)

    assert "limits nothing: typo" in caplog.text
