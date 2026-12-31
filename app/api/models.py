from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from app.api.deps import get_lifecycle, get_registry, require_admin
from app.schemas.discovery import (
    ModelDetail,
    ModelInfoResponse,
    ModelInfoRow,
    ModelObject,
    ModelsResponse,
    StopRequest,
    StopResponse,
)
from app.services.errors import UnknownModel
from app.services.lifecycle import Lifecycle
from app.services.registry import Listed, Registry

router = APIRouter()


def _object(item: Listed) -> ModelObject:
    return ModelObject(id=item.name, role=item.model.role, status=item.status)


@router.get("/models", response_model=ModelsResponse)
def list_models(registry: Registry = Depends(get_registry)) -> ModelsResponse:
    """Every alias and catalogue entry, stopped ones included."""
    return ModelsResponse(data=[_object(item) for item in registry.listing()])


@router.get("/models/{model_id:path}", response_model=ModelObject)
def get_model(model_id: str, registry: Registry = Depends(get_registry)) -> ModelObject:
    item = registry.find(model_id)
    if item is None:
        raise UnknownModel(f"There is no model '{model_id}'.", param="model")
    return _object(item)


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(registry: Registry = Depends(get_registry)) -> ModelInfoResponse:
    return ModelInfoResponse(
        data=[
            ModelInfoRow(
                model_name=item.name,
                model_info=ModelDetail(
                    entry=item.model.name,
                    model=item.model.model,
                    role=item.model.role,
                    runtime=item.model.runtime,
                    status=item.status,
                    memory=item.model.memory,
                ),
            )
            for item in registry.listing()
        ]
    )


@router.post("/model/stop", response_model=StopResponse, dependencies=[Depends(require_admin)])
async def stop_model(
    payload: StopRequest,
    registry: Registry = Depends(get_registry),
    lifecycle: Lifecycle = Depends(get_lifecycle),
) -> StopResponse:
    """Stop a model's container, however it was started.

    The body must be sent as JSON: a web page on another origin cannot do that.
    """
    names = await run_in_threadpool(registry.startable, payload.model)
    return StopResponse(model=payload.model, stopped=await lifecycle.stop(names))
