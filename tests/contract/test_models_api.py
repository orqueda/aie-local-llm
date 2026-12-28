from fastapi.testclient import TestClient


def test_list_models_has_the_running_chat_models(client: TestClient) -> None:
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["fake-model"]


def test_list_models_follows_what_is_running(client: TestClient, answering: set[str]) -> None:
    answering.add("idle")
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == [
        "fake-model",
        "idle-model",
    ]
    answering.clear()
    assert client.get("/v1/models").json()["data"] == []
