"""Typed decisions: passed through, so the model's own client library works with the gateway."""

from fastapi import APIRouter, Depends, Request, Response

from app.api import forward
from app.api.deps import get_lifecycle, get_proxy, get_registry
from app.schemas.openai import SystemOneRequest
from app.services.lifecycle import Lifecycle
from app.services.registry import Registry, Resolved
from app.services.reverse_proxy import Proxy

router = APIRouter()


@router.post("/systemone", response_model=None)
async def system_one(
    request: Request,
    payload: SystemOneRequest,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
    lifecycle: Lifecycle = Depends(get_lifecycle),
) -> Response:
    async def attempt(resolved: Resolved) -> Response:
        body = forward.outgoing(payload, resolved)
        record = forward.record_of(request)
        record.content("input", body)
        url = f"{resolved.model.url}/systemone"
        return await forward.send(proxy, url, body, "answers", record)

    return await forward.serve(
        request,
        registry,
        lifecycle,
        payload.model,
        ("decision",),
        attempt,
        sent=forward.asked(payload),
    )
