"""A small catalogue and fake model servers: no GPU, engine or network."""

import base64
import io
import json
import os
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.deps import get_parse_guard, get_proxy, get_registry, get_settings
from app.aux_models.launcher import Container
from app.core.catalogue import Catalogue
from app.main import app
from app.services.health import Prober
from app.services.parse_guards import ParseGuard
from app.services.registry import Registrations, Registry
from app.services.reverse_proxy import Proxy
from tests.fake_launcher import container

for _key in ("OPENAI_API_KEY", "VLLM_API_KEY", "AIE_LOCAL_LLM_API_KEY"):
    os.environ.pop(_key, None)
# Set to nothing rather than removed, so that the gateway does not fill them from a .env file.
for _key in ("GATEWAY_API_KEY", "AIE_INFERENCE_KEY_HASHES"):
    os.environ[_key] = ""
# Tests export no traces, whatever the environment asks for.
for _key in [k for k in os.environ if k.startswith("OTEL_") or k == "GATEWAY_TRACE_CONTENT"]:
    del os.environ[_key]


def image_bytes(kind: str = "PNG", size: tuple[int, int] = (2, 2)) -> bytes:
    """A small real image."""
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, kind)
    return out.getvalue()


PNG = image_bytes()
PNG_BASE64 = base64.b64encode(PNG).decode()
_IMAGE = "example/server@sha256:" + "0" * 64
# A name the gateway answers to.
BASE_URL = "http://127.0.0.1:9100"


def _remote(role: str, kind: str, name: str, **extra: Any) -> dict[str, Any]:
    return {
        "description": "A fake server.",
        "role": role,
        "kind": kind,
        "model": f"org/{name}",
        "base_url": f"http://{name}.test/v1",
        **extra,
    }


def make_catalogue() -> Catalogue:
    return Catalogue.model_validate(
        {
            "memory": {"reserve_gib": 8},
            "gateway": {"port": 9100, "max_upload_mb": 0.001},
            "aliases": {
                "chat-main": {"model": "small"},
                "judge": {"model": "small", "default_params": {"temperature": 0, "top_p": 0.5}},
                "kev-latest": {"model": "decider"},
            },
            "models": {
                "small": _remote("chat", "chat", "small", default_params={"temperature": 0.7}),
                "idle": {
                    "description": "Never running.",
                    "role": "chat",
                    "kind": "chat",
                    "model": "org/idle",
                    "runtime": "vllm",
                    "image": _IMAGE,
                    "port": 8999,
                    "max_model_len": 1024,
                    "memory": {"gpu_gib": 4, "host_gib": 1},
                },
                "decider": _remote("decision", "systemone", "decider"),
                "embedder": _remote("embed", "embeddings", "embedder", input_format="nemotron"),
                "plain-embedder": _remote("embed", "embeddings", "plain-embedder"),
                "ranker": _remote("rerank", "classify", "ranker"),
                "parser": _remote("parse", "chat", "parser"),
            },
        }
    )


def sse(*chunks: dict[str, Any], separator: str = "\n\n") -> bytes:
    events = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]
    return "".join(e + separator for e in events).encode()


class Stream(httpx.AsyncByteStream):
    """A streamed reply in small pieces, which notes when it is closed."""

    def __init__(self, body: bytes, size: int = 7) -> None:
        self.body, self.size = body, size
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self.body), self.size):
            yield self.body[start : start + self.size]

    async def aclose(self) -> None:
        self.closed = True


USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


class Servers:
    """Stands in for every model server, and records what each was sent."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.replies: list[httpx.Response | Exception] = []
        """Used first, in order, before the normal answers."""
        self.streams: list[Stream] = []
        self.headers: list[httpx.Headers] = []

    @property
    def last(self) -> dict[str, Any]:
        return self.requests[-1][1]

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        url = str(request.url)
        self.requests.append((url, body))
        self.headers.append(request.headers)
        if self.replies:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        path = request.url.path
        if path == "/classify":
            # The document's text is its own score.
            score = float(body["messages"][1]["content"][0]["text"])
            return _json({"data": [{"index": 0, "probs": [score]}], "usage": {"prompt_tokens": 4}})
        if path == "/v1/systemone":
            return _json({"model": body["model"], "answers": {"q": {"noul": 0.9}}})
        if path == "/v1/embeddings":
            return _json(
                {
                    "object": "list",
                    "model": body["model"],
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 3, "total_tokens": 3},
                }
            )
        if request.url.host == "parser.test":
            text = "<x_0.1><y_0.2>**Title**<x_0.5><y_0.3><class_Title>\n\n\n\nBody.</s>"
            return _json({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
        if body.get("stream"):
            return self._stream(body)
        choice: dict[str, Any] = {"index": 0, "finish_reason": "stop"}
        if path == "/v1/completions":
            choice["text"] = "hello back"
        else:
            choice["message"] = {"role": "assistant", "content": "hello back"}
        return _json(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [choice],
                "usage": USAGE,
            }
        )

    def _stream(self, body: dict[str, Any]) -> httpx.Response:
        def chunk(**extra: Any) -> dict[str, Any]:
            head = {"id": "c1", "object": "chat.completion.chunk", "created": 1}
            return head | {"model": body["model"]} | extra

        chunks = [
            chunk(choices=[{"index": 0, "delta": {"content": word}, "finish_reason": None}])
            for word in ("hello ", "stream")
        ]
        if (body.get("stream_options") or {}).get("include_usage"):
            chunks.append(chunk(choices=[], usage=USAGE))
        stream = Stream(sse(*chunks))
        self.streams.append(stream)
        return httpx.Response(200, stream=stream)


def _json(data: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=data)


@pytest.fixture
def answering() -> set[str]:
    """Names of the fake servers that answer; tests change it."""
    return {"small", "decider", "embedder", "plain-embedder", "ranker", "parser"}


@pytest.fixture
def starting() -> set[str]:
    """Entries with a container."""
    return set()


@pytest.fixture
def servers() -> Servers:
    return Servers()


@pytest.fixture
def registry(answering: set[str], starting: set[str]) -> Registry:
    catalogue = make_catalogue()

    def answers(url: str) -> bool:
        return httpx.URL(url).host.removesuffix(".test") in answering

    def containers() -> list[Container]:
        return [container(catalogue, name) for name in starting]

    return Registry.from_catalogue(
        catalogue, Prober(answers, ttl_s=0), Registrations(containers, ttl_s=0)
    )


@pytest.fixture
def client(registry: Registry, servers: Servers) -> Iterator[TestClient]:
    proxy = Proxy(httpx.AsyncClient(transport=httpx.MockTransport(servers.handle)), base_delay_s=0)
    settings = make_catalogue().gateway
    guard = ParseGuard(settings.parse, available_gib=lambda: 100.0)
    overrides: dict[Callable[..., Any], Callable[..., Any]] = {
        get_registry: lambda: registry,
        get_proxy: lambda: proxy,
        get_settings: lambda: settings,
        get_parse_guard: lambda: guard,
    }
    app.dependency_overrides.update(overrides)
    try:
        yield TestClient(app, base_url=BASE_URL)
    finally:
        app.dependency_overrides.clear()
