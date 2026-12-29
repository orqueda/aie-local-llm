"""The optional API key, and the headers that say what served a request."""

import hmac
import os
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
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

        async def annotate(message: Message) -> None:
            if message["type"] == "http.response.start":
                out = MutableHeaders(scope=message)
                out["x-request-id"] = request_id
                duration = (time.monotonic() - started) * 1000
                out["x-gateway-response-duration-ms"] = f"{duration:.1f}"
                out["x-gateway-attempted-fallbacks"] = "0"
                if model := state.get("model"):
                    out["x-gateway-model"] = model.name
                    out["x-gateway-model-api-base"] = model.url
            await send(message)

        if not _allowed(scope["path"], headers.get("authorization", "")):
            refusal = error_response(401, "A valid API key is required.", "authentication_error")
            await refusal(scope, receive, annotate)
            return
        await self.app(scope, receive, annotate)
