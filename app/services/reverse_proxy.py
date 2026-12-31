"""Forwarding to the model servers: one shared client, retries, errors and streaming.

A request is retried when the server was not reached, dropped the connection before answering, or
answered with a temporary error. A slow answer is not asked for again, and nothing is retried once
a stream has started.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any

import anyio
import httpx
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from app.core import unix_sockets
from app.services.errors import (
    GatewayError,
    UpstreamFailed,
    UpstreamRejected,
    UpstreamTimedOut,
)

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_UNREACHED = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError)
_EVENT_END = re.compile(rb"\r?\n\r?\n")


def new_client(*, timeout_s: float, max_connections: int) -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=max_connections)
    return httpx.AsyncClient(
        limits=limits,
        mounts=unix_sockets.async_mounts(limits),
        # Waiting for a free connection is not limited: requests queue here rather than fail.
        timeout=httpx.Timeout(timeout_s, connect=5.0, pool=None),
    )


def with_defaults(body: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    """``body``, with the defaults for the fields it does not have."""
    return {**defaults, **body}


def root_url(base_url: str) -> str:
    """Strip ``/v1``: some endpoints, such as ``/classify``, sit above it."""
    return base_url.removesuffix("/v1")


def _field_errors(detail: Any) -> str | None:
    """A list of field errors as one line, without the values that were sent along with them."""
    if not isinstance(detail, list):
        return None
    lines = []
    for item in detail:
        if isinstance(item, dict) and isinstance(item.get("msg"), str):
            loc = item.get("loc")
            where = ".".join(str(p) for p in loc if p != "body") if isinstance(loc, list) else ""
            lines.append(f"{where}: {item['msg']}" if where else item["msg"])
    return "; ".join(lines) or None


def _reason(response: httpx.Response) -> tuple[str, str | None]:
    """The server's message and error type, from any of the shapes servers use."""
    try:
        body = response.json()
    except ValueError:
        body = None
    message: Any = None
    kind: Any = None
    if isinstance(body, dict):
        error = body.get("error")
        source = error if isinstance(error, dict) else body
        message = source.get("message") or source.get("detail")
        message = _field_errors(message) or message
        kind = source.get("type")
    if not isinstance(message, str):
        message = f"The model server rejected the request ({response.status_code})."
    return message[:1000], kind if isinstance(kind, str) else None


def _failure(response: httpx.Response) -> GatewayError:
    status = response.status_code
    # 401 and 403 are between the gateway and the server, not the client's doing.
    if 400 <= status < 500 and status not in (401, 403):
        message, kind = _reason(response)
        return UpstreamRejected(message, status_code=status, type=kind)
    logger.error("Model server answered %s: %s", status, response.text[:500])
    return UpstreamFailed()


class Proxy:
    def __init__(
        self, client: httpx.AsyncClient, *, attempts: int = 3, base_delay_s: float = 0.05
    ) -> None:
        self.client = client
        self._attempts = attempts
        self._delay = base_delay_s

    async def send(
        self, url: str, body: Mapping[str, Any], *, stream: bool = False
    ) -> httpx.Response:
        """A successful response. With ``stream``, its body is unread and the caller closes it."""
        headers: dict[str, str] = {}
        TraceContextTextMapPropagator().inject(headers)  # nothing if no trace is current
        for attempt in range(1, self._attempts + 1):
            last = attempt == self._attempts
            try:
                request = self.client.build_request("POST", url, json=body, headers=headers)
                response = await self.client.send(request, stream=stream)
            except _UNREACHED as exc:
                logger.warning("Could not reach %s: %r", url, exc)
                if last:
                    raise UpstreamFailed() from exc
            except httpx.TimeoutException as exc:
                logger.error("Request to %s timed out: %r", url, exc)
                raise UpstreamTimedOut() from exc
            except httpx.HTTPError as exc:
                logger.error("Request to %s failed: %r", url, exc)
                raise UpstreamFailed() from exc
            else:
                if response.is_success:
                    return response
                if stream:
                    try:
                        await response.aread()
                    except httpx.HTTPError as exc:
                        raise UpstreamFailed() from exc
                    finally:
                        await response.aclose()
                if last or response.status_code not in TRANSIENT_STATUS_CODES:
                    raise _failure(response)
            await asyncio.sleep(self._delay * 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    async def json(self, url: str, body: Mapping[str, Any]) -> tuple[dict[str, Any], bytes]:
        """The server's answer, parsed and as sent."""
        response = await self.send(url, body)
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            logger.error("%s did not answer with a JSON object: %s", url, response.text[:200])
            raise UpstreamFailed()
        return data, response.content


def event_data(event: bytes) -> bytes:
    """What a server-sent event carries in its ``data`` lines."""
    lines = (line[5:].strip() for line in event.splitlines() if line.startswith(b"data:"))
    return b"".join(lines).strip()


def _usage_only(event: bytes) -> bool:
    """Whether a server-sent event carries the token counts and no choice."""
    data = event_data(event)
    if b'"usage"' not in data:
        return False
    try:
        chunk = json.loads(data)
    except ValueError:
        return False
    return isinstance(chunk, dict) and bool(chunk.get("usage")) and not chunk.get("choices")


async def relay(
    response: httpx.Response,
    *,
    drop_usage: bool,
    observe: Callable[[bytes], None] | None = None,
) -> AsyncIterator[bytes]:
    """The server's event stream, closing it when the client stops reading.

    ``drop_usage`` removes the usage-only chunk that the client did not ask for. ``observe`` sees
    every event, dropped ones included.
    """
    buffer = b""
    try:
        async for chunk in response.aiter_bytes():
            buffer += chunk
            events = []
            while end := _EVENT_END.search(buffer):
                event, buffer = buffer[: end.end()], buffer[end.end() :]
                events.append(event)
                if observe:
                    observe(event)
            if not drop_usage:
                yield chunk  # as the server cut it
                continue
            for event in events:
                if not _usage_only(event):
                    yield event
        if drop_usage and buffer:
            yield buffer
    except httpx.HTTPError as exc:
        logger.error("Stream from %s broke off: %r", response.url, exc)
        error = {"error": {"message": "The model server failed.", "type": "api_error"}}
        event = f"data: {json.dumps(error)}\n\n".encode()
        if observe:
            observe(event)
        yield event
    finally:
        # A client that left cancels this task; the upstream request must still be closed.
        with anyio.CancelScope(shield=True):
            await response.aclose()
