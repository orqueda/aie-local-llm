"""Keys, scopes, hosts and origins, as a client meets them."""

import logging
from dataclasses import replace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.auth import Access, KeyConfigError, digest
from tests.conftest import BASE_URL, Servers, make_catalogue

CHAT = {"model": "small", "messages": [{"role": "user", "content": "hi"}]}
# Every route that reaches a model or says something about one, without /v1.
ROUTES: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
    ("POST", "/chat/completions", CHAT),
    ("POST", "/completions", {"model": "small", "prompt": "hi"}),
    ("POST", "/embeddings", {"model": "embedder", "input": "hi"}),
    ("POST", "/rerank", {"model": "ranker", "query": "q", "documents": ["1.0"]}),
    ("POST", "/parse", {"model": "parser", "image_base64": "iVBORw0KGgo="}),
    ("POST", "/ocr", {"model": "parser", "image_base64": "iVBORw0KGgo="}),
    ("POST", "/systemone", {"model": "decider", "state": "s", "questions": {"q": {}}}),
    ("POST", "/model/stop", {"model": "idle"}),
    ("GET", "/models", None),
    ("GET", "/models/small", None),
    ("GET", "/model/info", None),
)
ELSEWHERE = ("/health", "/health/chat", "/metrics", "/docs", "/openapi.json")


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = ",".join(
        [
            f"user:{digest('infer-key')}",
            f"ops:{digest('admin-key')}:admin",
            f"prometheus:{digest('metrics-key')}:metrics",
        ]
    )
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", hashes)


@pytest.mark.usefixtures("keys")
def test_every_route_needs_a_key_with_and_without_v1(client: TestClient, servers: Servers) -> None:
    for method, path, body in ROUTES:
        for full in (path, f"/v1{path}"):
            for headers in ({}, bearer("wrong")):
                response = client.request(method, full, json=body, headers=headers)
                assert response.status_code == 401, full
                assert response.json()["error"]["type"] == "authentication_error"
    for path in ELSEWHERE:
        assert client.get(path).status_code == 401, path
    assert servers.requests == []


@pytest.mark.usefixtures("keys")
def test_the_probes_need_nothing(client: TestClient) -> None:
    for path in ("/health/liveliness", "/health/readiness"):
        assert client.get(path, headers={"Host": "anything", "Origin": "null"}).status_code == 200


@pytest.mark.usefixtures("keys")
def test_each_scope_reaches_what_it_should(client: TestClient) -> None:
    for key in ("infer-key", "admin-key"):
        response = client.post("/v1/chat/completions", json=CHAT, headers=bearer(key))
        assert response.status_code == 200
        assert client.get("/metrics", headers=bearer(key)).status_code == 200

    # "idle" is local and this gateway has no launcher: the admin gets as far as that.
    stop = {"model": "idle"}
    assert client.post("/v1/model/stop", json=stop, headers=bearer("infer-key")).status_code == 403
    assert client.post("/v1/model/stop", json=stop, headers=bearer("admin-key")).status_code == 503

    scraper = bearer("metrics-key")
    assert client.get("/metrics", headers=scraper).status_code == 200
    for method, path, body in ROUTES:
        response = client.request(method, f"/v1{path}", json=body, headers=scraper)
        assert response.status_code == 403, path
    assert client.get("/health", headers=scraper).status_code == 403


def test_the_plain_key_has_every_right(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "plain-key")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=bearer("plain-key")).status_code == 200
    stopped = client.post("/v1/model/stop", json={"model": "idle"}, headers=bearer("plain-key"))
    assert stopped.status_code == 503  # past the key and the scope


def test_without_a_key_the_gateway_is_open_on_loopback(client: TestClient) -> None:
    assert client.post("/v1/chat/completions", json=CHAT).status_code == 200
    assert client.post("/v1/model/stop", json={"model": "idle"}).status_code == 503


def test_without_a_key_nothing_is_answered_off_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the server was told to bind: the address the connection reached decides."""
    monkeypatch.setattr(app.state, "access", Access(hosts=frozenset({"192.0.2.1"})))
    client = TestClient(app, base_url="http://192.0.2.1:9100")
    assert client.get("/v1/models").status_code == 401


def test_require_auth_refuses_without_a_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app.state, "access", Access(require_auth=True))
    assert client.get("/v1/models").status_code == 401


@pytest.mark.parametrize("host", ["attacker.example", "attacker.example:9100", "a@127.0.0.1", ""])
def test_a_host_that_is_not_listed_is_refused(client: TestClient, host: str) -> None:
    response = client.get("/v1/models", headers={"Host": host})
    assert response.status_code == 400
    assert "allowed_hosts" in response.json()["error"]["message"]


@pytest.mark.parametrize("host", ["localhost:9100", "[::1]:9100", "127.0.0.1", "LocalHost."])
def test_the_loopback_names_are_accepted(client: TestClient, host: str) -> None:
    assert client.get("/v1/models", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("origin", ["http://attacker.example", "null", "http://127.0.0.1:8502"])
def test_another_sites_requests_are_refused(
    client: TestClient, servers: Servers, origin: str
) -> None:
    """The one a page can send without asking first: a form post to the parser."""
    response = client.post(
        "/v1/parse?auto_start=true",
        files={"file": ("page.png", b"\x89PNG\r\n\x1a\n0000", "image/png")},
        data={"model": "parser"},
        headers={"Origin": origin},
    )
    assert response.status_code == 403
    assert response.json()["error"]["type"] == "permission_error"
    assert servers.requests == []


def test_the_gateways_own_origin_and_listed_ones_are_accepted(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.get("/v1/models", headers={"Origin": BASE_URL}).status_code == 200
    listed = replace(app.state.access, origins=frozenset({"http://page.example"}))
    monkeypatch.setattr(app.state, "access", listed)
    allowed = client.get("/v1/models", headers={"Origin": "http://page.example"})
    assert allowed.status_code == 200


def test_the_listening_address_is_one_of_the_hosts() -> None:
    settings = make_catalogue().gateway
    named = settings.model_copy(update={"host": "192.0.2.7"})
    assert "192.0.2.7" in Access.from_settings(named).hosts
    everywhere = settings.model_copy(update={"host": "0.0.0.0"})
    assert "0.0.0.0" not in Access.from_settings(everywhere).hosts


@pytest.mark.parametrize(
    ("host", "require_auth"), [("0.0.0.0", False), ("192.0.2.1", False), ("127.0.0.1", True)]
)
def test_it_does_not_start_without_a_key_where_one_is_needed(host: str, require_auth: bool) -> None:
    with pytest.raises(KeyConfigError, match="python -m app.keys new"):
        Access(require_auth=require_auth).check_start(host)


def test_it_starts_on_loopback_without_a_key_or_anywhere_with_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Access().check_start("127.0.0.1") is False
    assert Access().check_start("localhost") is False
    monkeypatch.setenv("GATEWAY_API_KEY", "plain-key")
    assert Access(require_auth=True).check_start("0.0.0.0") is True


def test_starting_up_warns_when_it_is_open(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        with TestClient(app, base_url=BASE_URL):
            pass
    assert "No API key is configured" in caplog.text


def test_a_key_that_cannot_be_read_stops_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", "user:not-a-digest")
    with pytest.raises(KeyConfigError, match="entry 1"):
        with TestClient(app, base_url=BASE_URL):
            pass
