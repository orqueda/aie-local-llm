"""Resolve a request's model, fill in its default parameters and send it on."""

from collections.abc import Sequence
from typing import Any

from fastapi import Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from app.services.errors import UpstreamFailed
from app.services.registry import Registry, Resolved
from app.services.reverse_proxy import Proxy, relay, with_defaults
from app.services.telemetry import RequestRecord


def record_of(request: Request) -> RequestRecord:
    """The request's telemetry record, as the middleware left it."""
    record: RequestRecord | None = getattr(request.state, "record", None)
    return record or RequestRecord()


async def resolve(
    request: Request, registry: Registry, requested: str, roles: Sequence[str]
) -> Resolved:
    """The server for a request, noted for the response headers and the telemetry."""
    record = record_of(request)
    record.requested(requested)
    # Probing the server blocks, so it runs off the event loop.
    resolved = await run_in_threadpool(registry.resolve, requested, roles)
    request.state.model = resolved.model
    record.served(resolved.model.name, resolved.model.model, resolved.model.role)
    return resolved


def outgoing(payload: BaseModel, resolved: Resolved) -> dict[str, Any]:
    """What the caller sent, the defaults for what it left out, and the server's model id."""
    body = with_defaults(payload.model_dump(exclude_unset=True), resolved.default_params)
    body["model"] = resolved.model.model
    return body


async def send(
    proxy: Proxy,
    url: str,
    body: dict[str, Any],
    expect: str,
    record: RequestRecord,
    *,
    streamable: bool = False,
) -> Response:
    """The server's answer as sent, once it has the field the gateway relies on."""
    if streamable and body.get("stream"):
        return await _stream(proxy, url, body, record)
    data, raw = await proxy.json(url, body)
    if expect not in data:
        raise UpstreamFailed()
    record.usage(data.get("usage"))
    if expect != "data":  # vectors are of no use in a trace
        record.content("output", data[expect])
    return Response(content=raw, media_type="application/json")


async def _stream(
    proxy: Proxy, url: str, body: dict[str, Any], record: RequestRecord
) -> StreamingResponse:
    options = dict(body.get("stream_options") or {})
    wanted = bool(options.get("include_usage"))
    # Always asked for, to count tokens; removed again if the caller did not ask.
    body["stream_options"] = {**options, "include_usage": True}
    response = await proxy.send(url, body, stream=True)
    return StreamingResponse(
        relay(response, drop_usage=not wanted, observe=record.event),
        media_type="text/event-stream",
        background=BackgroundTask(response.aclose),
    )
