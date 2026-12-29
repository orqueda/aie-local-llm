"""Model lists, health, the key and the error shape."""

import pytest
from fastapi.testclient import TestClient


def statuses(client: TestClient) -> dict[str, str]:
    return {m["id"]: m["status"] for m in client.get("/v1/models").json()["data"]}


def test_every_alias_and_entry_is_listed_with_its_status(
    client: TestClient, starting: set[str]
) -> None:
    starting.add("idle")
    listed = statuses(client)
    assert list(listed)[:3] == ["chat-main", "judge", "kev-latest"]
    assert listed["chat-main"] == listed["small"] == "running"
    assert listed["idle"] == "starting"
    starting.clear()
    assert statuses(client)["idle"] == "stopped"


@pytest.mark.parametrize("name", ["chat-main", "small", "org/small"])
def test_one_model(client: TestClient, name: str) -> None:
    body = client.get(f"/v1/models/{name}").json()
    assert body["id"] == name and body["role"] == "chat" and body["status"] == "running"


def test_an_unknown_model(client: TestClient) -> None:
    response = client.get("/v1/models/nope")
    assert response.status_code == 404 and response.json()["error"]["code"] == "model_not_found"


def test_model_info(client: TestClient) -> None:
    rows = {r["model_name"]: r["model_info"] for r in client.get("/v1/model/info").json()["data"]}
    assert rows["idle"] == {
        "entry": "idle",
        "model": "org/idle",
        "role": "chat",
        "runtime": "vllm",
        "status": "stopped",
        "memory": {"gpu_gib": 4, "host_gib": 1},
    }
    assert rows["kev-latest"]["entry"] == "decider" and rows["kev-latest"]["memory"] is None


def test_health_groups_the_running_models(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert [m["name"] for m in body["chat"]] == ["small"]
    assert [m["name"] for m in body["decision"]] == ["decider"]
    assert [m["name"] for m in body["embed"]] == ["embedder", "plain-embedder"]


def test_health_is_ok_with_nothing_running(client: TestClient, answering: set[str]) -> None:
    answering.clear()
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["chat"] == []
    assert client.get("/health/rerank").json() == {"status": "unavailable", "rerank": []}
    assert client.get("/health/rerank").status_code == 503
    assert client.get("/health/speech").status_code == 400


def test_liveliness_and_readiness(client: TestClient) -> None:
    assert client.get("/health/liveliness").json() == {"status": "alive"}
    assert client.get("/health/readiness").json() == {"status": "ready"}


def test_with_a_key_set_everything_but_the_probes_needs_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GATEWAY_API_KEY", "test-key")
    for path in ("/v1/models", "/health", "/docs"):
        response = client.get(path)
        assert response.status_code == 401
        assert response.json()["error"]["type"] == "authentication_error"
        assert response.headers["x-request-id"]
    assert client.get("/v1/models", headers={"Authorization": "Bearer no"}).status_code == 401
    good = {"Authorization": "Bearer test-key"}
    assert client.get("/v1/models", headers=good).status_code == 200
    assert client.get("/health/liveliness").status_code == 200
    assert client.get("/health/readiness").status_code == 200


def test_unknown_paths_and_methods_have_the_same_error_shape(client: TestClient) -> None:
    for response in (client.get("/v1/nothing"), client.delete("/v1/models")):
        assert response.status_code in (404, 405)
        assert set(response.json()["error"]) == {"message", "type", "param", "code"}
