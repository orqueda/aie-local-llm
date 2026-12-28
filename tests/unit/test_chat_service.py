from app.services.chat.service import ChatService
from app.services.engines.base import ChatMessage, StreamEnd, TextDelta
from app.services.engines.fake import FakeEngine
from app.services.engines.health import Prober
from app.services.engines.registry import EngineRegistry, Target


def make_chat_service(engine: FakeEngine) -> ChatService:
    target = Target("fake", "chat", engine.model, "http://127.0.0.1/v1", "fake", engine)
    registry = EngineRegistry([target], Prober(lambda url: True))
    return ChatService(registry=registry)


def test_complete_sends_messages_unmodified() -> None:
    engine = FakeEngine().script("plain answer")
    chat_service = make_chat_service(engine)

    outcome = chat_service.complete("fake", [ChatMessage(role="user", content="hello")])

    assert outcome.content == "plain answer"
    assert engine.received_messages[0] == [ChatMessage(role="user", content="hello")]


def test_stream_yields_text_deltas_then_end() -> None:
    engine = FakeEngine().script("hello world")
    chat_service = make_chat_service(engine)

    events = list(chat_service.stream("fake", [ChatMessage(role="user", content="hi")]))

    assert isinstance(events[-1], StreamEnd)
    assert any(isinstance(e, TextDelta) for e in events)
