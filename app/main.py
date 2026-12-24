from dotenv import load_dotenv
from fastapi import FastAPI

from app.api import chat, health, models
from app.api.errors import register_exception_handlers
from app.core.config import REPO_ROOT

load_dotenv(REPO_ROOT / ".env")

app = FastAPI(
    title="aie-local-llm",
    description="OpenAI-compatible local-model gateway",
)

register_exception_handlers(app)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(models.router)
