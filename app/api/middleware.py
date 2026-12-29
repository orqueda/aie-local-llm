"""The optional API key, the headers that say what served a request, and its telemetry."""

import hmac
import os
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.errors import error_response

# Answered without a key, so that a supervisor can check the process.
OPEN_PATHS = ("/health/liveliness", "/health/readiness")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _allowed(path: str, authorization: str) -> bool:
    key = os.environ.get("GATEWAY_API_KEY")
    if not key or path in OPEN_PATHS:
        return True
    scheme, _, token = authorization.partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(token.encode(), key.encode())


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
            if not _allowed(scope["path"], headers.get("authorization", "")):
                refusal = error_response(
                    401, "A valid API key is required.", "authentication_error"
                )
                await refusal(scope, receive, annotate)
                return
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
