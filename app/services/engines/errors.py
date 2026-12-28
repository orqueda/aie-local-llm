class EngineError(Exception):
    """Base error for engine failures.

    `safe_message` is user-facing; exception details are logged server-side only.
    """

    safe_message = "The local model backend is unavailable. Please try again shortly."
    status_code = 502


class TransientEngineError(EngineError):
    """A retryable failure (timeout, connection error, 5xx)."""


class EngineNotFoundError(EngineError):
    safe_message = "The requested model/engine is not configured."


class EngineNotRunningError(EngineError):
    """A configured model whose server does not answer."""

    status_code = 503

    def __init__(self, name: str) -> None:
        super().__init__(f"'{name}' is not running")
        self.safe_message = (
            f"The model is not running. Start it with: uv run python -m app.aux_models up {name}"
        )
