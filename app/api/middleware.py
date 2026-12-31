"""Who is let in, the headers that say what served a request, and its telemetry."""

import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.errors import error_response
from app.services.auth import Refusal

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class GatewayMiddleware:
    """Plain ASGI, so that streamed responses and client disconnects pass through untouched."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        headers = Headers(scope=scope)
        given = headers.get("x-request-id", "")
        request_id = given if _REQUEST_ID.match(given) else uuid.uuid4().hex
        state = scope.setdefault("state", {})
        telemetry = scope["app"].state.telemetry
        record = telemetry.start(scope["method"], scope["path"], headers)
        record.set({"gateway.request_id": request_id})
        state["record"] = record
        status: int | None = None
        ended: float | None = None

        async def annotate(message: Message) -> None:
            nonlocal status, ended
            if message["type"] == "http.response.start":
                status = message["status"]
                out = MutableHeaders(scope=message)
                out["x-request-id"] = request_id
                duration = (time.monotonic() - started) * 1000
                out["x-gateway-response-duration-ms"] = f"{duration:.1f}"
                out["x-gateway-attempted-fallbacks"] = str(state.get("fallbacks", 0))
                if model := state.get("model"):
                    out["x-gateway-model"] = model.name
                    out["x-gateway-model-api-base"] = model.url
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                ended = time.monotonic()

        try:
            server = scope.get("server")
            # Before the body is read: a refused upload is never taken in.
            verdict = scope["app"].state.access.admit(
                # As the routes see it, below a root path if the server was given one.
                path=scope["path"].removeprefix(scope.get("root_path", "")),
                scheme=scope.get("scheme", "http"),
                server=server[0] if server else None,
                host=headers.get("host", ""),
                origin=headers.get("origin"),
                authorization=headers.get("authorization", ""),
            )
            if isinstance(verdict, Refusal):
                refusal = error_response(verdict.status, verdict.message, verdict.type)
                await refusal(scope, receive, annotate)
                return
            state["key_scope"] = verdict
            await self.app(scope, receive, annotate)
        except ClientDisconnect:
            raise  # not a failure of the gateway or the model
        except Exception:
            status = status or 500
            record.failed("api_error")
            raise
        finally:
            # Reached after the last chunk, and when a client leaves part way through.
            for release in state.get("releases", ()):
                release()  # the model is no longer in use
            telemetry.finish(
                record,
                status or 499,  # nothing was sent: the client left first
                ended=ended or time.monotonic(),
                disconnected=ended is None,
            )
