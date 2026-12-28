from fastapi import APIRouter, Depends, Response

from app.api.deps import get_engine_registry
from app.core.catalogue import ROLES, Role
from app.schemas.chat import HealthResponse, RunningModel
from app.services.engines.registry import EngineRegistry

router = APIRouter()


def _running(registry: EngineRegistry, role: str) -> list[RunningModel]:
    return [RunningModel(name=t.name, model=t.model, url=t.url) for t in registry.running(role)]


@router.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
def health(registry: EngineRegistry = Depends(get_engine_registry)) -> HealthResponse:
    """200 while the gateway is up, whatever is running."""
    return HealthResponse(status="ok", **{role: _running(registry, role) for role in ROLES})


@router.get("/health/{role}", response_model=HealthResponse, response_model_exclude_none=True)
def health_of(
    role: Role, response: Response, registry: EngineRegistry = Depends(get_engine_registry)
) -> HealthResponse:
    """503 if no model of this role is running."""
    models = _running(registry, role)
    if not models:
        response.status_code = 503
    return HealthResponse(status="ok" if models else "unavailable", **{role: models})
