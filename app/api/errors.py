"""Every error leaves the gateway in the OpenAI shape."""

import logging
from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.api.forward import record_of
from app.services.errors import GatewayError

logger = logging.getLogger(__name__)


def error_response(
    status_code: int,
    message: str,
    type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    error = {"message": message, "type": type, "param": param, "code": code}
    return JSONResponse(status_code=status_code, content={"error": error}, headers=headers)


def _describe(errors: Sequence[Any]) -> str:
    """Which fields are wrong, without repeating what was sent."""
    parts = []
    for error in errors:
        field = ".".join(str(p) for p in error.get("loc", ()) if p != "body")
        parts.append(f"{field}: {error.get('msg')}" if field else str(error.get("msg")))
    return "; ".join(parts[:5]) or "Invalid request."


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        message = _describe(exc.errors())
        logger.warning("Validation error on %s: %s", request.url.path, message)
        record_of(request).failed("invalid_request_error")
        return error_response(400, message)

    @app.exception_handler(GatewayError)
    async def _gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        logger.warning("%s on %s: %s", type(exc).__name__, request.url.path, exc.message)
        record_of(request).failed(exc.code or exc.type)
        return error_response(
            exc.status_code, exc.message, exc.type, exc.code, exc.param, exc.headers
        )

    @app.exception_handler(HTTPException)
    async def _http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        return error_response(exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s", request.url.path)
        return error_response(500, "Internal server error.", "api_error")
