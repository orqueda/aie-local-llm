import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_chat_service, get_engine_registry
from app.main import app
from app.services.chat.service import ChatService
from app.services.engines.fake import FakeEngine
from app.services.engines.health import Prober
from app.services.engines.registry import EngineRegistry, Target

for _key in ("OPENAI_API_KEY", "VLLM_API_KEY", "AIE_LOCAL_LLM_API_KEY"):
    os.environ.pop(_key, None)


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine(name="fake", model="fake-model")


@pytest.fixture
def answering() -> set[str]:
    """Names of the fake servers that answer; tests change it."""
    return {"fake", "embedder"}


def _target(name: str, role: str, model: str, engine: FakeEngine | None = None) -> Target:
    return Target(name, role, model, f"http://127.0.0.1/{name}/v1", name, engine)


@pytest.fixture
def fake_registry(fake_engine: FakeEngine, answering: set[str]) -> EngineRegistry:
    targets = [
        _target("fake", "chat", "fake-model", fake_engine),
        _target("idle", "chat", "idle-model", FakeEngine(name="idle", model="idle-model")),
        _target("embedder", "embed", "embed-model"),
    ]
    return EngineRegistry(targets, Prober(answering.__contains__, ttl_s=0))


@pytest.fixture
def chat_service(fake_registry: EngineRegistry) -> ChatService:
    return ChatService(registry=fake_registry)


@pytest.fixture
def client(fake_registry: EngineRegistry, chat_service: ChatService) -> Iterator[TestClient]:
    app.dependency_overrides[get_engine_registry] = lambda: fake_registry
    app.dependency_overrides[get_chat_service] = lambda: chat_service
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
