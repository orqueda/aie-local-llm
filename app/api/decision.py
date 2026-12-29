"""Typed decisions: passed through, so the model's own client library works with the gateway."""

from fastapi import APIRouter, Depends, Request, Response

from app.api import forward
from app.api.deps import get_proxy, get_registry
from app.schemas.openai import SystemOneRequest
from app.services.registry import Registry
from app.services.reverse_proxy import Proxy

router = APIRouter()


@router.post("/systemone", response_model=None)
async def system_one(
    request: Request,
    payload: SystemOneRequest,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
) -> Response:
    resolved = await forward.resolve(request, registry, payload.model, ("decision",))
    body = forward.outgoing(payload, resolved)
    record = forward.record_of(request)
    record.content("input", body)
    return await forward.send(proxy, f"{resolved.model.url}/systemone", body, "answers", record)
