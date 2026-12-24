from functools import lru_cache

from app.core.settings import get_settings
from app.services.chat.service import ChatService
from app.services.engines.registry import EngineRegistry


@lru_cache
def get_engine_registry() -> EngineRegistry:
    return EngineRegistry.from_config(get_settings().engines)


@lru_cache
def get_chat_service() -> ChatService:
    return ChatService(registry=get_engine_registry())
