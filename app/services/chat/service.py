import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from app.services.engines.base import ChatMessage, StreamEnd, TextDelta, Usage
from app.services.engines.registry import EngineRegistry


@dataclass
class ChatOutcome:
    content: str
    model: str
    finish_reason: str
    usage: Usage | None


class ChatService:
    def __init__(self, registry: EngineRegistry) -> None:
        self._registry = registry

    def complete(self, model: str, messages: list[ChatMessage], **params: Any) -> ChatOutcome:
        engine = self._registry.resolve(model)
        result = engine.chat(messages, **params)
        return ChatOutcome(
            content=result.content,
            model=result.model,
            finish_reason=result.finish_reason,
            usage=result.usage,
        )

    def stream(
        self, model: str, messages: list[ChatMessage], **params: Any
    ) -> Iterator[TextDelta | StreamEnd]:
        """The model is looked up now, not at the first chunk, so that a failure has a status."""
        return self._registry.resolve(model).stream_chat(messages, **params)


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def now_epoch() -> int:
    return int(time.time())
