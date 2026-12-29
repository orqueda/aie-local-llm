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
    ) -> None:
        super().__init__(message)
        self.message = message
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


class UpstreamRejected(GatewayError):
    """The model server refused the request; its status and reason are passed on."""

    type = "invalid_request_error"
