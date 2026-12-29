import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from app.api import decision, health, metrics, models, openai_compat, parse, rerank
from app.api.errors import register_exception_handlers
from app.api.middleware import GatewayMiddleware
from app.core.catalogue import get_catalogue
from app.core.config import REPO_ROOT
from app.services.host_metrics import MemoryMetrics
from app.services.reverse_proxy import Proxy, new_client
from app.services.telemetry import Telemetry

load_dotenv(REPO_ROOT / ".env")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_catalogue().gateway
    async with new_client(
        timeout_s=settings.timeout_seconds, max_connections=settings.max_connections
    ) as client:
        app.state.proxy = Proxy(client)
        telemetry, unconfigured = Telemetry.from_env(), app.state.telemetry
        app.state.telemetry = telemetry
        memory = MemoryMetrics()
        telemetry.registry.register(memory)
        sampling = asyncio.create_task(memory.run())
        try:
            yield
        finally:
            sampling.cancel()
            app.state.telemetry = unconfigured
            await asyncio.to_thread(telemetry.shutdown)


app = FastAPI(
    title="aie-local-llm",
    description="One OpenAI-compatible address for the local models",
    lifespan=lifespan,
    # FastAPI's own telemetry would export a second span per request and log errors with their
    # messages, which can quote what was sent. The gateway records its own (services/telemetry.py).
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
        "operation_spans": False,
        "auto_configure": False,
    },
)

# Replaced at startup with one that reads the environment; this one exports nothing.
app.state.telemetry = Telemetry()
app.add_middleware(GatewayMiddleware)
register_exception_handlers(app)

app.include_router(health.router)
app.include_router(metrics.router)
for api in (openai_compat, decision, rerank, parse, models):
    app.include_router(api.router, prefix="/v1")
    # Also without /v1, for clients that add their own paths to the base address.
    app.include_router(api.router, include_in_schema=False)
