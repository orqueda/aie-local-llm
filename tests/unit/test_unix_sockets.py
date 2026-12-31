"""Reaching a model server on a Unix socket, against a stand-in server on a real one."""

import dataclasses
import json
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingUnixStreamServer

import httpx
import pytest

from app.aux_models.launcher import healthy, wait_for_server
from app.core import unix_sockets
from app.core.catalogue import get_catalogue
from app.services.health import Prober, answers
from app.services.registry import Registrations, Registry
from app.services.reverse_proxy import Proxy, new_client
from tests.fake_launcher import container


class Handler(BaseHTTPRequestHandler):
    def _reply(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._reply(b"{}")

    def do_POST(self) -> None:
        sent = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self._reply(json.dumps({"path": self.path, "sent": sent}).encode())

    def log_message(self, format: str, *args: object) -> None:
        pass

    def address_string(self) -> str:
        return "socket"


@pytest.fixture
def path() -> Iterator[str]:
    """The socket of a running server. Under /tmp, because such a path has to be short."""
    directory = Path(tempfile.mkdtemp(prefix="aie-"))
    server = ThreadingUnixStreamServer(str(directory / "server.sock"), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield str(directory / "server.sock")
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(directory)


def test_the_gateway_reaches_a_registered_socket_server(path: str) -> None:
    catalogue = get_catalogue()
    found = dataclasses.replace(container(catalogue, "qwen3.5-9b"), port="", socket=path)
    registry = Registry.from_catalogue(
        catalogue, Prober(answers, ttl_s=0), Registrations(lambda: [found])
    )
    model = registry.resolve("chat-main", ["chat"]).model

    assert model.url == "http://qwen3.5-9b.socket/v1"
    assert model.probe_url == "http://qwen3.5-9b.socket/health"


@pytest.mark.anyio
async def test_the_proxy_sends_to_the_socket(path: str) -> None:
    url = unix_sockets.url_for("Some_Model", path)
    async with new_client(timeout_s=5, max_connections=2) as client:
        data, _ = await Proxy(client).json(f"{url}/chat/completions", {"model": "m"})

    assert data == {"path": "/v1/chat/completions", "sent": {"model": "m"}}


def test_probes_and_the_readiness_wait_use_the_socket(path: str) -> None:
    url = unix_sockets.url_for("qwen3.5-9b", path)

    assert healthy(path) and answers(f"{url.removesuffix('/v1')}/health")
    assert wait_for_server(url, time.time(), 5, 0.1) >= 0


def test_a_server_that_is_gone_does_not_answer(path: str) -> None:
    url = unix_sockets.url_for("gone", f"{path}.gone")

    assert not healthy(f"{path}.gone") and not answers(f"{url}/models")
    assert not answers("http://never-seen.socket/health")


def test_other_hosts_are_not_sent_to_a_socket() -> None:
    with httpx.Client(mounts=unix_sockets.mounts()) as client:
        ordinary = client._transport_for_url(httpx.URL("http://127.0.0.1:8000/v1"))
        socket = client._transport_for_url(httpx.URL("http://a.socket/v1"))
    assert ordinary is client._transport and socket is not client._transport
