from typing import Any

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from tests.conftest import BASE_URL, USAGE, Servers, Stream, sse

MESSAGES = [{"role": "user", "content": "hi"}]


def chat(client: TestClient, model: str = "small", **fields: Any) -> Any:
    return client.post(
        "/v1/chat/completions", json={"model": model, "messages": MESSAGES, **fields}
    )


def test_the_request_is_passed_on_with_the_servers_model_id(
    client: TestClient, servers: Servers
) -> None:
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    response = chat(client, tools=tools, response_format={"type": "json_object"})

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello back"
    url, body = servers.requests[0]
    assert url == "http://small.test/v1/chat/completions"
    assert body == {
        "model": "org/small",
        "messages": MESSAGES,
        "tools": tools,
        "response_format": {"type": "json_object"},
        "temperature": 0.7,
    }


@pytest.mark.parametrize(
    ("model", "sent", "expected"),
    [
        ("small", {}, {"temperature": 0.7}),
        ("chat-main", {}, {"temperature": 0.7}),
        ("org/small", {}, {"temperature": 0.7}),
        ("judge", {}, {"temperature": 0, "top_p": 0.5}),
        ("judge", {"temperature": 1.5}, {"temperature": 1.5, "top_p": 0.5}),
    ],
)
def test_names_and_default_parameters(
    client: TestClient,
    servers: Servers,
    model: str,
    sent: dict[str, float],
    expected: dict[str, float],
) -> None:
    assert chat(client, model, **sent).status_code == 200
    assert servers.last == {"model": "org/small", "messages": MESSAGES} | expected


def test_headers_say_what_served_the_request(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "chat-main", "messages": MESSAGES},
        headers={"X-Request-ID": "trace-1"},
    )
    assert response.headers["x-request-id"] == "trace-1"
    assert response.headers["x-gateway-model"] == "small"
    assert response.headers["x-gateway-model-api-base"] == "http://small.test/v1"
    assert response.headers["x-gateway-attempted-fallbacks"] == "0"
    assert float(response.headers["x-gateway-response-duration-ms"]) >= 0
    assert chat(client).headers["x-request-id"] != "trace-1"


@pytest.mark.parametrize("wanted", [False, True])
def test_a_stream_is_relayed_and_usage_only_if_asked(
    client: TestClient, servers: Servers, wanted: bool
) -> None:
    fields: dict[str, Any] = {"stream_options": {"include_usage": True}} if wanted else {}
    response = chat(client, stream=True, **fields)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert servers.last["stream_options"] == {"include_usage": True}
    assert '"hello "' in response.text and response.text.endswith("data: [DONE]\n\n")
    assert ('"total_tokens"' in response.text) is wanted
    assert servers.streams[0].closed


def test_a_stream_that_breaks_off_ends_with_an_error_event(
    client: TestClient, servers: Servers
) -> None:
    class Broken(Stream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            yield sse({"choices": [{"delta": {"content": "a"}}]})
            raise httpx.ReadError("gone")

    servers.replies.append(httpx.Response(200, stream=Broken(b"")))
    response = chat(client, stream=True)
    assert response.status_code == 200
    assert response.text.rstrip().endswith('"type": "api_error"}}')


@pytest.mark.parametrize("stream", [False, True])
def test_a_model_that_is_not_running_is_503_with_the_start_command(
    client: TestClient, servers: Servers, stream: bool
) -> None:
    response = chat(client, "idle", stream=stream)
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "model_not_running" and "up idle" in error["message"]
    assert servers.requests == []


@pytest.mark.parametrize(
    ("model", "status", "message"),
    [("nope", 404, "no model 'nope'"), ("embedder", 400, "has the role embed")],
)
def test_unknown_and_unfitting_models(
    client: TestClient, model: str, status: int, message: str
) -> None:
    response = chat(client, model)
    assert response.status_code == status
    assert message in response.json()["error"]["message"]
    assert response.json()["error"]["param"] == "model"


def test_an_invalid_request_is_400_and_does_not_echo_it(client: TestClient) -> None:
    response = client.post("/v1/chat/completions", json={"model": "small", "secret": "s3cret"})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "messages" in response.json()["error"]["message"]
    assert "s3cret" not in response.text


@pytest.mark.parametrize(
    "reply",
    [
        {"error": {"message": "too long", "type": "BadRequestError"}},
        {"object": "error", "message": "too long", "type": "BadRequestError"},
    ],
)
def test_the_servers_refusal_is_passed_on(
    client: TestClient, servers: Servers, reply: dict[str, object]
) -> None:
    servers.replies.append(httpx.Response(400, json=reply))
    for stream in (False, True):
        if stream:
            servers.replies.append(httpx.Response(400, json=reply))
        response = chat(client, stream=stream)
        assert response.status_code == 400
        assert response.json()["error"]["message"] == "too long"
        assert response.json()["error"]["type"] == "BadRequestError"


def test_a_failing_server_is_retried_then_502_without_its_detail(
    client: TestClient, servers: Servers
) -> None:
    servers.replies += [httpx.Response(500, text="traceback: /secret/path")] * 3
    response = chat(client)
    assert response.status_code == 502 and "secret" not in response.text
    assert len(servers.requests) == 3


def test_one_missed_connection_is_retried(client: TestClient, servers: Servers) -> None:
    servers.replies.append(httpx.ConnectError("refused"))
    assert chat(client).status_code == 200 and len(servers.requests) == 2


def test_a_slow_answer_is_not_asked_for_again(client: TestClient, servers: Servers) -> None:
    servers.replies.append(httpx.ReadTimeout("slow"))
    assert chat(client).status_code == 502 and len(servers.requests) == 1


def test_completions(client: TestClient, servers: Servers) -> None:
    response = client.post("/v1/completions", json={"model": "small", "prompt": "Once"})
    assert response.json()["choices"][0]["text"] == "hello back"
    assert servers.requests[0][0] == "http://small.test/v1/completions"


def test_paths_without_v1(client: TestClient) -> None:
    response = client.post("/chat/completions", json={"model": "small", "messages": MESSAGES})
    assert response.status_code == 200


def test_an_openai_sdk_client_chats_and_embeds(client: TestClient) -> None:
    sdk = openai.OpenAI(base_url=f"{BASE_URL}/v1", api_key="unused", http_client=client)

    answer = sdk.chat.completions.create(model="chat-main", messages=[*MESSAGES])  # type: ignore[list-item]
    assert answer.choices[0].message.content == "hello back"
    assert answer.usage is not None and answer.usage.total_tokens == USAGE["total_tokens"]

    stream = sdk.chat.completions.create(model="small", messages=[*MESSAGES], stream=True)  # type: ignore[list-item]
    pieces: list[Any] = list(stream)
    assert "".join(c.choices[0].delta.content or "" for c in pieces) == "hello stream"

    vectors = sdk.embeddings.create(model="embedder", input="hi", encoding_format="float")
    assert vectors.data[0].embedding == [0.1, 0.2]

    assert "chat-main" in [m.id for m in sdk.models.list()]
