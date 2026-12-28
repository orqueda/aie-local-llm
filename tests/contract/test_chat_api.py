import pytest
from fastapi.testclient import TestClient

from app.services.engines.fake import FakeEngine


def test_chat_completions_basic(client: TestClient, fake_engine: FakeEngine) -> None:
    fake_engine.script("hello back")

    response = client.post(
        "/v1/chat/completions",
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "hello back"


def test_chat_completions_unknown_model_returns_502(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 502


@pytest.mark.parametrize("stream", [False, True])
def test_chat_completions_for_a_model_that_is_not_running_is_503(
    client: TestClient, stream: bool
) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "idle-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        },
    )
    assert response.status_code == 503
    assert "up idle" in response.json()["detail"]


def test_chat_completions_rejects_invalid_payload(client: TestClient) -> None:
    response = client.post("/v1/chat/completions", json={"model": "fake-model"})
    assert response.status_code == 422


def test_chat_completions_stream_emits_sse(client: TestClient, fake_engine: FakeEngine) -> None:
    fake_engine.script("stream me")

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "data: [DONE]" in body
    assert "stream" in body
