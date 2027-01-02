"""Failures the gateway reports, each with its HTTP status and OpenAI-style error fields."""


class GatewayError(Exception):
    """``message`` is shown to the client; keep server internals out of it."""

    status_code = 500
    type = "api_error"
    code: str | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        type: str | None = None,
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.headers = headers
        self.param = param
        self.status_code = status_code or self.status_code
        self.type = type or self.type
        self.code = code or self.code


class BadRequest(GatewayError):
    status_code = 400
    type = "invalid_request_error"


class UnknownModel(GatewayError):
    status_code = 404
    type = "invalid_request_error"
    code = "model_not_found"


class ModelNotRunning(GatewayError):
    status_code = 503
    type = "service_unavailable_error"
    code = "model_not_running"


class UpstreamFailed(GatewayError):
    """The model server did not answer usefully. The detail is logged, not returned."""

    status_code = 502

    def __init__(self, message: str = "The model server failed. Please try again shortly.") -> None:
        super().__init__(message)


class ModelStarting(GatewayError):
    """Still loading when the request had waited long enough."""

    status_code = 503
    type = "service_unavailable_error"
    code = "model_starting"


class CannotStart(GatewayError):
    """A model that was to be started on request was not."""

    status_code = 503
    type = "service_unavailable_error"
    code = "model_start_failed"


class ModelBusy(GatewayError):
    """A start or a stop of the model is under way, so it cannot be stopped or started now."""

    status_code = 409
    type = "invalid_request_error"
    code = "model_busy"


class CannotStop(GatewayError):
    status_code = 503
    type = "service_unavailable_error"
    code = "model_stop_failed"


class UpstreamRejected(GatewayError):
    """The model server refused the request; its status and reason are passed on."""

    type = "invalid_request_error"


class UpstreamTimedOut(UpstreamFailed):
    """The server was reached and stayed silent: asking another would double the wait."""


class Forbidden(GatewayError):
    """The key is good but does not allow this."""

    status_code = 403
    type = "permission_error"


class RateLimited(GatewayError):
    """The key's allowance for the minute is used up."""

    status_code = 429
    type = "rate_limit_error"
    code = "rate_limit_exceeded"


class UnsupportedImage(BadRequest):
    """The bytes are not of a type the parser reads."""

    status_code = 415


class ParserBusy(GatewayError):
    """Every parse slot stayed taken for as long as the request would wait."""

    status_code = 503
    type = "service_unavailable_error"
    code = "parser_busy"


class LowMemory(GatewayError):
    """The host has too little memory to take on a page."""

    status_code = 503
    type = "service_unavailable_error"
    code = "low_memory"


class ClientLeft(Exception):
    """The client went before its answer was ready. Nothing is sent: not a ``GatewayError``."""
