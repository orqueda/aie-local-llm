"""Starting on request and falling back, through the API."""

import asyncio
import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_lifecycle, get_proxy, get_registry
from app.core.catalogue import Catalogue
from app.main import app
from app.services.auth import digest
from app.services.health import Prober
from app.services.lifecycle import Lifecycle
from app.services.registry import Registrations, Registry
from app.services.reverse_proxy import Proxy
from tests.conftest import BASE_URL
from tests.fake_launcher import FakeLauncher, entry


def remote(name: str, role: str = "chat", **extra: Any) -> dict[str, Any]:
    kind = {"chat": "chat", "embed": "embeddings"}[role]
    return {
        "description": "A fake server.",
        "role": role,
        "kind": kind,
        "model": f"org/{name}",
        "base_url": f"http://{name}.test/v1",
        **extra,
    }


def catalogue() -> Catalogue:
    return Catalogue.model_validate(
        {
            "memory": {"reserve_gib": 8},
            "gateway": {"port": 9100},
            "aliases": {"main": {"model": "first", "default_params": {"temperature": 0}}},
            "models": {
                "first": remote("first", fallbacks=["second", "third"]),
                "second": remote("second", default_params={"top_p": 0.5}),
                "third": remote("third"),
                "cold": entry(8001, 40, auto_start=True),
                "hand": entry(8002, 40),
                "vectors": remote("vectors", "embed", fallbacks=["spare"], vector_space="v1"),
                "spare": remote("spare", "embed", vector_space="v1", input_format="nemotron"),
            },
        }
    )


class Setup:
    """Which servers answer, what each was sent, and how the named ones fail."""

    def __init__(self) -> None:
        self.answering = {"first", "second", "third", "vectors", "spare"}
        self.replies: dict[str, int | Exception] = {}
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.launcher = FakeLauncher(
            catalogue(),
            on_up=lambda name: self.answering.add(name),
            on_down=lambda name: self.answering.discard(name),
        )
        self.registry = Registry.from_catalogue(
            self.launcher.catalogue,
            Prober(self._answers, ttl_s=0),
            Registrations(self.launcher.containers, ttl_s=0),
        )
        self.lifecycle = Lifecycle(
            self.launcher.catalogue,
            self.launcher,  # type: ignore[arg-type]
            note=self.registry.note,
        )
        self.proxy = Proxy(
            httpx.AsyncClient(transport=httpx.MockTransport(self._handle)), base_delay_s=0
        )

    def _name(self, url: str) -> str:
        parsed = httpx.URL(url)
        if parsed.host.endswith(".test"):
            return parsed.host.removesuffix(".test")
        models = self.launcher.catalogue.models
        return next(n for n, e in models.items() if e.port == parsed.port)

    def _answers(self, url: str) -> bool:
        return self._name(url) in self.answering

    def _handle(self, request: httpx.Request) -> httpx.Response:
        name = self._name(str(request.url))
        body = json.loads(request.content)
        self.sent.append((name, body))
        reply = self.replies.get(name)
        if isinstance(reply, Exception):
            raise reply
        if reply:
            return httpx.Response(reply, json={"error": {"message": f"{name} said {reply}"}})
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [], "model": name})
        if body.get("stream"):
            return httpx.Response(200, text=f'data: {{"model": "{name}"}}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [], "model": name})

    @property
    def tried(self) -> list[str]:
        """Each server sent to, once, in order."""
        return list(dict.fromkeys(name for name, _ in self.sent))


@pytest.fixture
def setup() -> Iterator[Setup]:
    made = Setup()
    overrides: dict[Callable[..., Any], Callable[..., Any]] = {
        get_registry: lambda: made.registry,
        get_proxy: lambda: made.proxy,
        get_lifecycle: lambda: made.lifecycle,
    }
    app.dependency_overrides.update(overrides)
    try:
        yield made
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def client(setup: Setup) -> TestClient:
    return TestClient(app, base_url=BASE_URL)


def chat(model: str, **extra: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


def test_a_stopped_model_is_started_only_on_request(client: TestClient, setup: Setup) -> None:
    refused = client.post("/v1/chat/completions", json=chat("cold"))
    assert refused.status_code == 503
    message = refused.json()["error"]["message"]
    assert message.endswith(
        "It needs 40.0 GiB and 100.0 GiB is free. Send the header X-Auto-Start: true, or start it "
        "with: uv run python -m app.aux_models up cold"
    )
    assert setup.launcher.ups == []

    answer = client.post(
        "/v1/chat/completions", json=chat("cold"), headers={"X-Auto-Start": "true"}
    )
    assert answer.status_code == 200 and answer.headers["x-gateway-model"] == "cold"
    assert setup.launcher.ups == ["cold"]
    # Running now: no header needed, and nothing is started again.
    assert client.post("/v1/chat/completions", json=chat("cold")).status_code == 200
    assert setup.launcher.ups == ["cold"]


def test_the_query_parameter_starts_it_too(client: TestClient, setup: Setup) -> None:
    answer = client.post("/v1/chat/completions?auto_start=true", json=chat("cold"))
    assert answer.status_code == 200
    assert "auto_start" not in setup.sent[-1][1]


def test_a_model_without_auto_start_is_not_started(client: TestClient, setup: Setup) -> None:
    response = client.post(
        "/v1/chat/completions", json=chat("hand"), headers={"X-Auto-Start": "true"}
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_running"
    assert "X-Auto-Start" not in response.json()["error"]["message"]
    assert setup.launcher.ups == []


def test_ten_concurrent_requests_make_one_start(setup: Setup) -> None:
    setup.launcher.release.clear()

    async def run() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as http:
            requests = [
                asyncio.create_task(
                    http.post(
                        "/v1/chat/completions", json=chat("cold"), headers={"X-Auto-Start": "true"}
                    )
                )
                for _ in range(10)
            ]
            await asyncio.sleep(0.2)
            setup.launcher.release.set()
            return list(await asyncio.gather(*requests))

    assert [r.status_code for r in asyncio.run(run())] == [200] * 10
    assert setup.launcher.ups == ["cold"]


def test_a_start_that_fails_says_so(client: TestClient, setup: Setup) -> None:
    setup.launcher.fails.add("cold")
    response = client.post(
        "/v1/chat/completions", json=chat("cold"), headers={"X-Auto-Start": "true"}
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_start_failed"
    assert "secret" not in response.text


def test_a_model_in_use_is_released_when_the_answer_ends(client: TestClient, setup: Setup) -> None:
    for model, stream in (("first", False), ("first", True)):
        client.post("/v1/chat/completions", json=chat(model, stream=stream))
    setup.replies["first"] = 400
    client.post("/v1/chat/completions", json=chat("first"))
    assert setup.lifecycle._in_flight["first"] == 0


@pytest.mark.parametrize("failure", [None, 500, httpx.ConnectError("refused")])
def test_the_next_running_fallback_answers(
    client: TestClient, setup: Setup, failure: int | Exception | None
) -> None:
    if failure is None:
        setup.answering.discard("first")
    else:
        setup.replies["first"] = failure
    response = client.post("/v1/chat/completions", json=chat("main"))
    assert response.status_code == 200
    assert response.headers["x-gateway-model"] == "second"
    assert response.headers["x-gateway-attempted-fallbacks"] == "1"
    body = setup.sent[-1][1]
    # The fallback's own defaults, and those of the alias that was asked for.
    assert (body["model"], body["top_p"], body["temperature"]) == ("org/second", 0.5, 0)


def test_fallbacks_are_tried_in_order_and_streams_fall_back_too(
    client: TestClient, setup: Setup
) -> None:
    setup.replies.update(first=503, second=502)
    response = client.post("/v1/chat/completions", json=chat("first", stream=True))
    assert response.status_code == 200 and '"third"' in response.text
    assert response.headers["x-gateway-attempted-fallbacks"] == "2"
    assert setup.tried == ["first", "second", "third"]


@pytest.mark.parametrize("failure", [400, 422, httpx.ReadTimeout("slow")])
def test_a_refusal_or_a_silent_server_does_not_fall_back(
    client: TestClient, setup: Setup, failure: int | Exception
) -> None:
    setup.replies["first"] = failure
    response = client.post("/v1/chat/completions", json=chat("first"))
    assert response.status_code == (502 if isinstance(failure, Exception) else failure)
    assert setup.tried == ["first"]


def test_when_every_one_fails_the_last_failure_is_reported(
    client: TestClient, setup: Setup
) -> None:
    setup.replies["first"] = 500
    setup.answering -= {"second", "third"}
    response = client.post("/v1/chat/completions", json=chat("first"))
    assert response.status_code == 502
    assert response.headers["x-gateway-attempted-fallbacks"] == "0"


def test_an_embedding_fallback_applies_its_own_input_format(
    client: TestClient, setup: Setup
) -> None:
    setup.answering.discard("vectors")
    body = {"model": "vectors", "input": "text", "input_type": "query"}
    response = client.post("/v1/embeddings", json=body)
    assert response.status_code == 200 and response.headers["x-gateway-model"] == "spare"
    assert setup.sent[-1][1]["input"] == "query: text"


def by_hand(setup: Setup, name: str) -> None:
    """A model someone started themselves."""
    setup.launcher.running[name] = ""
    setup.answering.add(name)


def test_a_model_started_by_hand_is_stopped_when_a_request_says_so(
    client: TestClient, setup: Setup
) -> None:
    by_hand(setup, "hand")
    assert client.post("/v1/chat/completions", json=chat("hand")).status_code == 200

    stopped = client.post("/v1/model/stop", json={"model": "hand"})
    assert stopped.json() == {"model": "hand", "stopped": ["hand"]}
    assert setup.launcher.downs == ["hand"]
    # Removed at once: neither served nor listed as running.
    assert client.post("/v1/chat/completions", json=chat("hand")).status_code == 503
    assert client.get("/v1/models/hand").json()["status"] == "stopped"
    # Nothing left to stop, which is not an error.
    again = client.post("/model/stop", json={"model": "hand"})
    assert again.status_code == 200 and again.json()["stopped"] == []


def test_only_the_named_model_is_stopped(client: TestClient, setup: Setup) -> None:
    by_hand(setup, "hand")
    by_hand(setup, "cold")
    answer = client.post("/v1/model/stop", json={"model": "org/model-8001"})
    assert answer.json()["stopped"] == ["cold"]
    assert list(setup.launcher.running) == ["hand"]


@pytest.mark.parametrize(
    "model, status, code",
    [("nothing", 404, "model_not_found"), ("main", 400, None)],
    ids=["unknown", "run elsewhere"],
)
def test_what_cannot_be_stopped(
    client: TestClient, setup: Setup, model: str, status: int, code: str | None
) -> None:
    response = client.post("/v1/model/stop", json={"model": model})
    assert response.status_code == status and response.json()["error"]["code"] == code
    assert setup.launcher.downs == []


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", None])
def test_a_stop_must_be_sent_as_json(
    client: TestClient, setup: Setup, content_type: str | None
) -> None:
    # What a web page of another origin can send without the gateway's permission.
    by_hand(setup, "hand")
    headers = {"Content-Type": content_type} if content_type else {}
    response = client.post("/v1/model/stop", content='{"model": "hand"}', headers=headers)
    assert response.status_code == 400
    assert client.get("/v1/model/stop?model=hand").status_code in (404, 405)
    assert setup.launcher.downs == []


def test_a_stop_needs_the_key_when_one_is_set(
    client: TestClient, setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "test-key")
    by_hand(setup, "hand")
    assert client.post("/v1/model/stop", json={"model": "hand"}).status_code == 401
    assert setup.launcher.downs == []


def test_only_an_admin_key_stops_a_model(
    client: TestClient, setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashes = f"user:{digest('infer-key')},ops:{digest('admin-key')}:admin"
    monkeypatch.setenv("AIE_INFERENCE_KEY_HASHES", hashes)
    by_hand(setup, "hand")
    for path in ("/v1/model/stop", "/model/stop"):
        refused = client.post(
            path, json={"model": "hand"}, headers={"Authorization": "Bearer infer-key"}
        )
        assert refused.status_code == 403
        assert refused.json()["error"]["type"] == "permission_error"
    assert setup.launcher.downs == []

    stopped = client.post(
        "/v1/model/stop", json={"model": "hand"}, headers={"Authorization": "Bearer admin-key"}
    )
    assert stopped.status_code == 200
    assert stopped.json()["stopped"] == ["hand"]
