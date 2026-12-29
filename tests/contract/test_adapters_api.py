"""Embeddings, typed decisions, reranking and parsing."""

import base64
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.conftest import Servers

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16
PNG_URL = "data:image/png;base64," + base64.b64encode(PNG).decode()


def embed(client: TestClient, **fields: Any) -> Any:
    return client.post("/v1/embeddings", json={"model": "embedder", **fields})


def test_embeddings_without_input_type_are_unchanged(client: TestClient, servers: Servers) -> None:
    assert embed(client, input=["query: a <b>"]).status_code == 200
    assert servers.last == {"model": "org/embedder", "input": ["query: a <b>"]}


@pytest.mark.parametrize(
    ("kind", "prefix"), [("query", "query: "), ("passage", "passage: "), ("document", "passage: ")]
)
def test_input_type_applies_the_models_format(
    client: TestClient, servers: Servers, kind: str, prefix: str
) -> None:
    assert embed(client, input=["a <b>"], input_type=kind).status_code == 200
    assert servers.last == {
        "model": "org/embedder",
        "input": [f"{prefix}a <\u200cb>"],
        "add_special_tokens": False,
    }
    embed(client, input="a", input_type=kind)
    assert servers.last["input"] == f"{prefix}a"


def test_a_model_without_a_format_gets_input_type_as_sent(
    client: TestClient, servers: Servers
) -> None:
    client.post(
        "/v1/embeddings", json={"model": "plain-embedder", "input": "a", "input_type": "query"}
    )
    assert servers.last == {"model": "org/plain-embedder", "input": "a", "input_type": "query"}


@pytest.mark.parametrize(
    "fields", [{"input": [1, 2], "input_type": "query"}, {"input": "a", "input_type": "?"}, {}]
)
def test_bad_embedding_requests(client: TestClient, fields: dict[str, Any]) -> None:
    assert embed(client, **fields).status_code == 400


def test_a_decision_is_passed_through(client: TestClient, servers: Servers) -> None:
    request = {
        "model": "kev-latest",
        "state": "Order late.",
        "questions": {"q": {"type": "noul", "instructions": "Urgent?"}},
    }
    response = client.post("/v1/systemone", json=request)
    assert response.json()["answers"] == {"q": {"noul": 0.9}}
    assert response.headers["x-gateway-model"] == "decider"
    assert servers.requests == [
        ("http://decider.test/v1/systemone", request | {"model": "org/decider"})
    ]


def test_only_chat_and_completions_stream(client: TestClient, servers: Servers) -> None:
    request = {"model": "decider", "state": "x", "questions": {"q": {"type": "noul"}}}
    response = client.post("/v1/systemone", json=request | {"stream": True})
    assert response.json()["answers"] and servers.last["stream"] is True
    assert "stream_options" not in servers.last


def test_a_decision_needs_questions(client: TestClient) -> None:
    response = client.post(
        "/v1/systemone", json={"model": "decider", "state": "x", "questions": {}}
    )
    assert response.status_code == 400


def rerank(client: TestClient, documents: list[Any], **fields: Any) -> Any:
    body = {"model": "ranker", "query": "q", "documents": documents, **fields}
    return client.post("/v1/rerank", json=body)


def test_documents_come_back_best_first(client: TestClient, servers: Servers) -> None:
    body = rerank(client, ["-2", {"text": "3"}, "0"]).json()

    assert [r["index"] for r in body["results"]] == [1, 2, 0]
    scores = [r["relevance_score"] for r in body["results"]]
    assert scores == pytest.approx([0.9526, 0.5, 0.1192], abs=1e-4)
    assert all("document" not in r for r in body["results"])
    assert body["meta"]["tokens"]["input_tokens"] == 12
    url, sent = servers.requests[0]
    assert url == "http://ranker.test/classify"
    assert sent["model"] == "org/ranker" and sent["use_activation"] is False


def test_top_n_and_returned_documents(client: TestClient) -> None:
    body = rerank(client, ["1", "900", "-900"], top_n=2, return_documents=True).json()
    assert [r["document"] for r in body["results"]] == [{"text": "900"}, {"text": "1"}]
    assert body["results"][0]["relevance_score"] == 1.0


def test_one_failed_pair_fails_the_request(client: TestClient, servers: Servers) -> None:
    servers.replies.append(httpx.Response(400, json={"message": "too long"}))
    response = rerank(client, ["1", "2"])
    assert response.status_code == 400 and response.json()["error"]["message"] == "too long"


@pytest.mark.parametrize("documents", [[], [{"image": "x"}]])
def test_rerank_takes_text_documents(client: TestClient, documents: list[Any]) -> None:
    assert rerank(client, documents).status_code == 400


def test_parse_takes_a_file_upload(client: TestClient, servers: Servers) -> None:
    response = client.post(
        "/v1/parse", data={"model": "parser"}, files={"file": ("page.png", PNG, "image/png")}
    )
    assert response.status_code == 200, response.text
    assert response.json() == {
        "object": "ocr",
        "model": "org/parser",
        "pages": [{"index": 0, "markdown": "**Title**\n\nBody.", "finish_reason": "stop"}],
        "usage_info": {"pages_processed": 1},
    }
    content = servers.last["messages"][0]["content"]
    assert "<output_markdown>" in content[0]["text"]
    assert content[1]["image_url"]["url"] == PNG_URL
    assert servers.last["temperature"] == 0 and servers.last["skip_special_tokens"] is False


@pytest.mark.parametrize(
    "source",
    [
        {"image_base64": base64.b64encode(PNG).decode()},
        {"url": PNG_URL},
        {"document": {"type": "image_url", "image_url": PNG_URL}},
        {"document": {"type": "document_url", "document_url": {"url": PNG_URL}}},
    ],
)
def test_parse_takes_json(client: TestClient, servers: Servers, source: dict[str, Any]) -> None:
    response = client.post("/v1/ocr", json={"model": "parser", "output_format": "text", **source})
    assert response.status_code == 200, response.text
    content = servers.last["messages"][0]["content"]
    assert "<output_plain>" in content[0]["text"]
    assert content[1]["image_url"]["url"] == PNG_URL


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.parametrize(
    ("source", "status", "message"),
    [
        ({"url": "http://127.0.0.1:8010/v1/models"}, 400, "does not fetch"),
        ({"image_base64": "%%%"}, 400, "base64"),
        ({"image_base64": b64(b"%PDF-1.7")}, 400, "PDF"),
        ({"image_base64": b64(b"hello")}, 400, "not an image"),
        ({"image_base64": b64(PNG + b"0" * 2000)}, 413, "too large"),
        ({"image_base64": b64(PNG + b"0" * 100_000)}, 413, "too large"),
        ({}, 400, "exactly one"),
        ({"url": PNG_URL, "image_base64": b64(PNG)}, 400, "exactly one"),
        ({"document": {"type": "image_url"}}, 400, "needs image_url"),
    ],
)
def test_what_parse_refuses(
    client: TestClient, servers: Servers, source: dict[str, Any], status: int, message: str
) -> None:
    response = client.post("/v1/parse", json={"model": "parser", **source})
    assert response.status_code == status, response.text
    assert message in response.json()["error"]["message"]
    assert servers.requests == []


def test_parse_upload_without_a_file(client: TestClient) -> None:
    response = client.post("/v1/parse", data={"model": "parser"}, files={"other": b"x"})
    assert response.status_code == 400 and "file" in response.json()["error"]["message"]
