"""Model servers that listen on a Unix socket instead of a port.

Such a server is addressed by a URL with a host of its own, ``<name>.socket``. The host resolves
nowhere: a client given the mounts below sends its requests to the server's socket.
"""

from __future__ import annotations

import httpx

SUFFIX = ".socket"
_PATTERN = f"all://*{SUFFIX}"
_paths: dict[str, str] = {}


def url_for(name: str, path: str) -> str:
    """The base URL of the server called ``name`` that listens on the socket at ``path``."""
    host = name.lower() + SUFFIX
    _paths[host] = path
    return f"http://{host}/v1"


def _path(request: httpx.Request) -> str:
    path = _paths.get(request.url.host)
    if path is None:
        raise httpx.ConnectError(f"no socket is known for {request.url.host}", request=request)
    return path


class _Transport(httpx.BaseTransport):
    def __init__(self) -> None:
        self._open: dict[str, httpx.HTTPTransport] = {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = _path(request)
        if path not in self._open:
            self._open.setdefault(path, httpx.HTTPTransport(uds=path))
        return self._open[path].handle_request(request)

    def close(self) -> None:
        for transport in self._open.values():
            transport.close()


class _AsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, limits: httpx.Limits) -> None:
        self._limits = limits
        self._open: dict[str, httpx.AsyncHTTPTransport] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = _path(request)
        if path not in self._open:
            self._open[path] = httpx.AsyncHTTPTransport(uds=path, limits=self._limits)
        return await self._open[path].handle_async_request(request)

    async def aclose(self) -> None:
        for transport in self._open.values():
            await transport.aclose()


def mounts() -> dict[str, httpx.BaseTransport]:
    """For an ``httpx.Client``; other hosts are reached as usual."""
    return {_PATTERN: _Transport()}


def async_mounts(limits: httpx.Limits) -> dict[str, httpx.AsyncBaseTransport]:
    """For an ``httpx.AsyncClient``, with ``limits`` for each socket."""
    return {_PATTERN: _AsyncTransport(limits)}
