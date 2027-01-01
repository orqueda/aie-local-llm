import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from app.api import decision, health, metrics, models, openai_compat, parse, rerank
from app.api.deps import get_registry
from app.api.errors import register_exception_handlers
from app.api.middleware import GatewayMiddleware
from app.aux_models.launcher import Launcher
from app.core.catalogue import get_catalogue
from app.core.config import REPO_ROOT
from app.services.auth import Access, configured_keys
from app.services.host_metrics import MemoryMetrics
from app.services.lifecycle import STARTED_BY, Lifecycle
from app.services.parse_guards import ParseGuard
from app.services.rate_limiter import RateLimiter
from app.services.reverse_proxy import Proxy, new_client
from app.services.telemetry import Telemetry

load_dotenv(REPO_ROOT / ".env")

logger = logging.getLogger("uvicorn.error")  # the log the server prints
logging.getLogger("uvicorn.access").addFilter(metrics.without_stopped_scrapes)


def _lifecycle() -> Lifecycle:
    """Starts and stops models through a launcher that may not download anything."""
    catalogue = get_catalogue()
    launcher = Launcher(
        os.environ.get("NEMOTRON_CACHE_DIR") or catalogue.cache_dir,
        reserve_gib=catalogue.memory.reserve_gib,
        echo=logger.info,
        started_by=STARTED_BY,
        socket_dir=catalogue.socket_dir,
        compose_dir=catalogue.compose_dir,
    )
    return Lifecycle(catalogue, launcher, note=get_registry().note)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_catalogue().gateway
    access = Access.from_settings(settings)
    if not access.check_start(settings.host):  # raises if it must not run without a key
        logger.warning(
            "No API key is configured: any program on this machine can use the gateway and stop "
            "models. Create one with: uv run python -m app.keys new NAME"
        )
    app.state.access = access
    if unknown := set(settings.rate_limits) - {key.label for key in configured_keys()}:
        logger.warning(
            "gateway.rate_limits names no configured key, so it limits nothing: %s",
            ", ".join(sorted(unknown)),
        )
    app.state.limiter = RateLimiter(settings.rate_limits)
    app.state.parse_guard = ParseGuard(settings.parse)
    app.state.lifecycle = _lifecycle()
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
            app.state.lifecycle.close()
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
# Replaced at startup with the settings of the catalogue.
app.state.access = Access()
# Replaced at startup with the limits of the catalogue; this one has none.
app.state.limiter = RateLimiter()
# Replaced at startup with the limits of the catalogue.
app.state.parse_guard = ParseGuard()
# Replaced at startup; this one starts no model.
app.state.lifecycle = Lifecycle()
app.add_middleware(GatewayMiddleware)
register_exception_handlers(app)

app.include_router(health.router)
app.include_router(metrics.router)
for api in (openai_compat, decision, rerank, parse, models):
    app.include_router(api.router, prefix="/v1")
    # Also without /v1, for clients that add their own paths to the base address.
    app.include_router(api.router, include_in_schema=False)
