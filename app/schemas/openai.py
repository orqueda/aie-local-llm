"""Requests that are forwarded to a model server.

Only what the gateway needs is checked. Every other field is kept and passed on, so tool calls,
``response_format``, thinking switches and image input reach the server as sent.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Forwarded(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)


class ChatCompletionRequest(_Forwarded):
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None


class CompletionRequest(_Forwarded):
    prompt: str | list[str] | list[int] | list[list[int]]
    stream: bool = False
    stream_options: dict[str, Any] | None = None


class EmbeddingRequest(_Forwarded):
    input: str | list[str] | list[int] | list[list[int]] | None = None
    messages: list[dict[str, Any]] | None = None
    input_type: str | None = None

    @model_validator(mode="after")
    def _has_input(self) -> "EmbeddingRequest":
        if self.input is None and self.messages is None:
            raise ValueError("give input, or messages")
        return self


class SystemOneRequest(_Forwarded):
    """Typed decisions about ``state``: named questions of type noul, choice or score."""

    state: Any
    questions: dict[str, dict[str, Any]] = Field(min_length=1)
