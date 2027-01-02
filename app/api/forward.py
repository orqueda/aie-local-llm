"""Resolve a request's model, fill in its default parameters and send it on."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from fastapi import Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from app.services.auth import Caller
from app.services.errors import (
    ClientLeft,
    GatewayError,
    ModelNotRunning,
    UpstreamFailed,
    UpstreamTimedOut,
)
from app.services.lifecycle import Lifecycle
from app.services.rate_limiter import RateLimiter, estimate
from app.services.registry import Model, Registry, Resolved
from app.services.reverse_proxy import Proxy, relay, with_defaults
from app.services.telemetry import RequestRecord


def record_of(request: Request) -> RequestRecord:
    """The request's telemetry record, as the middleware left it."""
    record: RequestRecord | None = getattr(request.state, "record", None)
    return record or RequestRecord()


def _asked_to_start(request: Request) -> bool:
    given = request.headers.get("x-auto-start") or request.query_params.get("auto_start") or ""
    return given.strip().lower() == "true"


# The request as it would be sent, given the defaults of the entry and the alias.
Asked = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def asked(payload: BaseModel) -> Asked:
    """``Asked`` for a request that is forwarded as it came."""
    return lambda defaults: with_defaults(payload.model_dump(exclude_unset=True), defaults)


def _reserve(request: Request, resolved: Resolved, sent: Asked) -> None:
    """Hold the tokens this request is expected to use, if its key is limited."""
    caller: Caller | None = getattr(request.state, "caller", None)
    limiter: RateLimiter = request.app.state.limiter
    if caller is None or not limiter.limits_tokens(caller.label):
        return
    endpoint = record_of(request).endpoint
    generates = endpoint is not None and endpoint.kind in ("LLM", "TOOL")
    expected = estimate(sent(resolved.default_params), generates=generates)
    # Settled by the middleware when the response ends.
    request.state.reservation = limiter.reserve(caller.label, expected)


async def _unless_the_client_leaves[T](request: Request, work: Awaitable[T]) -> T:
    """What ``work`` returns. If the client goes first, it is cancelled and ``ClientLeft`` raised.

    Cancelling closes the connection to the model server, which then stops working on the request.
    The request's body must have been read: what is left to receive is the client's leaving.
    """

    async def gone() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    sending = asyncio.ensure_future(work)
    leaving = asyncio.ensure_future(gone())
    try:
        await asyncio.wait((sending, leaving), return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Also reached when this request is itself cancelled.
        leaving.cancel()
        abandoned = sending.cancel()  # False once it has finished
        if abandoned:
            await asyncio.wait((sending,))  # until its connection is closed
    if abandoned:
        raise ClientLeft
    return sending.result()


async def serve[T](
    request: Request,
    registry: Registry,
    lifecycle: Lifecycle,
    requested: str,
    roles: Sequence[str],
    attempt: Callable[[Resolved], Awaitable[T]],
    *,
    sent: Asked,
) -> T:
    """Answer with the requested model: ``attempt`` sends the request to the server it is given.

    A stopped model is started first if the entry and the request allow it. If it cannot answer,
    its fallbacks that are running are tried in turn.
    """
    record = record_of(request)
    record.requested(requested)
    named = registry.fitting(requested, roles)
    # Before anything is started or sent.
    _reserve(request, registry.resolved(requested, named[0]), sent)
    # Released by the middleware once the response, streamed ones included, has ended.
    releases: list[Callable[[], None]] = request.state.releases

    async def alive(models: Sequence[Model]) -> list[Model]:
        # Probing a server blocks, so it runs off the event loop.
        return await run_in_threadpool(registry.alive, models)

    async def use(model: Model) -> T:
        release = lifecycle.acquire(model.name)
        if release is None:  # it is being stopped to make room
            raise registry.not_running(requested, model)
        releases.append(release)
        request.state.model = model
        record.served(model.name, model.model, model.role)
        record.sent = True
        try:
            with record.current():
                sending = attempt(registry.resolved(requested, model))
                return await _unless_the_client_leaves(request, sending)
        except GatewayError:
            release()
            raise

    failure: GatewayError | None = None
    running = [m for m in await alive(named) if not lifecycle.stopping(m.name)]
    model = running[0] if running else None
    if model is None:
        asked = _asked_to_start(request)
        startable = next((m for m in named if lifecycle.may_start(m.name, asked)), None)
        if startable:
            try:
                await lifecycle.ensure(startable.name)
                # Read again: it is registered now, maybe on the port someone started it with.
                models = await run_in_threadpool(lambda: registry.models)
                model = models[startable.name]
            except GatewayError as exc:
                failure = exc
    if model is not None:
        try:
            return await use(model)
        except UpstreamTimedOut:
            raise
        except (UpstreamFailed, ModelNotRunning) as exc:
            failure = exc

    first = model or named[0]
    tried = 0
    for name in first.fallbacks:
        fallback = registry.models[name]
        if not await alive([fallback]):
            continue
        tried += 1
        request.state.fallbacks = tried
        record.set({"gateway.fallbacks": tried})
        try:
            return await use(fallback)
        except UpstreamTimedOut:
            raise
        except (UpstreamFailed, ModelNotRunning) as exc:
            failure = exc
    if failure:
        raise failure
    note = await run_in_threadpool(lifecycle.memory_note, first.name)
    raise registry.not_running(requested, first, note)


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
