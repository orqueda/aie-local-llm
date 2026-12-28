from fastapi.testclient import TestClient


def test_health_groups_the_running_models(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert [m["name"] for m in body["chat"]] == ["fake"]
    assert body["embed"] == [
        {"name": "embedder", "model": "embed-model", "url": "http://127.0.0.1/embedder/v1"}
    ]
    assert body["rerank"] == [] and body["parse"] == []


def test_health_is_ok_with_nothing_running(client: TestClient, answering: set[str]) -> None:
    answering.clear()
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["chat"] == []


def test_health_of_one_role(client: TestClient) -> None:
    response = client.get("/health/embed")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "embed": [
            {"name": "embedder", "model": "embed-model", "url": "http://127.0.0.1/embedder/v1"}
        ],
    }


def test_health_of_a_role_with_nothing_running_is_503(client: TestClient) -> None:
    response = client.get("/health/rerank")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "rerank": []}


def test_health_of_an_unknown_role_is_rejected(client: TestClient) -> None:
    assert client.get("/health/speech").status_code == 422
