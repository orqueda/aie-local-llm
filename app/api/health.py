from fastapi import APIRouter, Depends, Response

from app.api.deps import get_registry
from app.core.catalogue import ROLES, Role
from app.schemas.discovery import HealthResponse, ProbeResponse, RunningModel
from app.services.registry import Registry

router = APIRouter()


def _running(registry: Registry, role: str) -> list[RunningModel]:
    return [RunningModel(name=m.name, model=m.model, url=m.url) for m in registry.running(role)]


@router.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
def health(registry: Registry = Depends(get_registry)) -> HealthResponse:
    """200 while the gateway is up, whatever is running."""
    return HealthResponse(status="ok", **{role: _running(registry, role) for role in ROLES})


@router.get("/health/liveliness", response_model=ProbeResponse)
def liveliness() -> ProbeResponse:
    """The process answers."""
    return ProbeResponse(status="alive")


@router.get("/health/readiness", response_model=ProbeResponse)
def readiness(registry: Registry = Depends(get_registry)) -> ProbeResponse:
    """The configuration is loaded."""
    return ProbeResponse(status="ready")


@router.get("/health/{role}", response_model=HealthResponse, response_model_exclude_none=True)
def health_of(
    role: Role, response: Response, registry: Registry = Depends(get_registry)
) -> HealthResponse:
    """503 if no model of this role is running."""
    models = _running(registry, role)
    if not models:
        response.status_code = 503
    return HealthResponse(status="ok" if models else "unavailable", **{role: models})
