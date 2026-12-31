"""Chat, completions and embeddings."""

from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from app.api import forward
from app.api.deps import (
    get_lifecycle,
    get_parse_guard,
    get_proxy,
    get_registry,
    get_settings,
)
from app.core.catalogue import Gateway
from app.schemas.openai import ChatCompletionRequest, CompletionRequest, EmbeddingRequest
from app.services.adapters.formats import embed_input
from app.services.errors import BadRequest
from app.services.lifecycle import Lifecycle
from app.services.parse_guards import ParseGuard
from app.services.registry import Registry, Resolved
from app.services.reverse_proxy import Proxy

router = APIRouter()

# The parser speaks the chat API too.
CHAT_ROLES = ("chat", "parse")
_KINDS = {"query": "query", "passage": "passage", "document": "passage"}


@router.post("/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    payload: ChatCompletionRequest,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
    lifecycle: Lifecycle = Depends(get_lifecycle),
    settings: Gateway = Depends(get_settings),
    guard: ParseGuard = Depends(get_parse_guard),
) -> Response:
    forward.record_of(request).requested(payload.model)
    if any(m.role == "parse" for m in registry.fitting(payload.model, CHAT_ROLES)):
        # The parser takes chat requests too: the same limits hold, before anything is started.
        request.state.releases.append(guard.admit())
        max_image = int(settings.max_upload_mb * 1024 * 1024)
        guard.check_chat(payload.model_dump(exclude_unset=True), max_image)

    async def attempt(resolved: Resolved) -> Response:
        body = forward.outgoing(payload, resolved)
        record = forward.record_of(request)
        record.content("input", body)
        url = f"{resolved.model.url}/chat/completions"
        if resolved.model.role != "parse":
            return await forward.send(proxy, url, body, "choices", record, streamable=True)
        release = await guard.acquire()
        try:
            response = await forward.send(proxy, url, body, "choices", record, streamable=True)
        except BaseException:
            release()
            raise
        if isinstance(response, StreamingResponse):
            request.state.releases.append(release)  # held while the parser is writing
        else:
            release()
        return response

    return await forward.serve(
        request,
        registry,
        lifecycle,
        payload.model,
        CHAT_ROLES,
        attempt,
        sent=forward.asked(payload),
    )


@router.post("/completions", response_model=None)
async def completions(
    request: Request,
    payload: CompletionRequest,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
    lifecycle: Lifecycle = Depends(get_lifecycle),
) -> Response:
    async def attempt(resolved: Resolved) -> Response:
        body = forward.outgoing(payload, resolved)
        record = forward.record_of(request)
        record.content("input", body)
        url = f"{resolved.model.url}/completions"
        return await forward.send(proxy, url, body, "choices", record, streamable=True)

    return await forward.serve(
        request, registry, lifecycle, payload.model, ("chat",), attempt, sent=forward.asked(payload)
    )


def _formatted(body: dict[str, Any], input_format: str | None) -> dict[str, Any]:
    """Apply the model's input format when the request says what the text is.

    Without ``input_type``, or for a model with no format of its own, the request is unchanged.
    """
    kind = body.get("input_type")
    if kind is None or input_format is None:
        return body
    if kind not in _KINDS:
        raise BadRequest("input_type must be query, passage or document.", param="input_type")
    given = body.get("input")
    texts = [given] if isinstance(given, str) else given
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise BadRequest("With input_type, input must be text.", param="input")
    formatted = [embed_input(text, _KINDS[kind]) for text in texts]
    rest = {key: value for key, value in body.items() if key != "input_type"}
    return rest | {
        "input": formatted[0] if isinstance(given, str) else formatted,
        "add_special_tokens": False,
    }


@router.post("/embeddings", response_model=None)
async def embeddings(
    request: Request,
    payload: EmbeddingRequest,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
    lifecycle: Lifecycle = Depends(get_lifecycle),
) -> Response:
    async def attempt(resolved: Resolved) -> Response:
        body = forward.outgoing(payload, resolved)
        record = forward.record_of(request)
        record.content("input", body)
        body = _formatted(body, resolved.model.input_format)
        url = f"{resolved.model.url}/embeddings"
        return await forward.send(proxy, url, body, "data", record)

    return await forward.serve(
        request,
        registry,
        lifecycle,
        payload.model,
        ("embed",),
        attempt,
        sent=forward.asked(payload),
    )
