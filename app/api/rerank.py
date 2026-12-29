import uuid

from fastapi import APIRouter, Depends, Request

from app.api import forward
from app.api.deps import get_proxy, get_registry
from app.schemas.rerank import (
    RerankMeta,
    RerankRequest,
    RerankResponse,
    RerankResult,
    RerankTokens,
    TextDocument,
)
from app.services.adapters import rerank
from app.services.registry import Registry
from app.services.reverse_proxy import Proxy

router = APIRouter()


@router.post("/rerank", response_model=RerankResponse, response_model_exclude_none=True)
async def rerank_documents(
    request: Request,
    payload: RerankRequest,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
) -> RerankResponse:
    """Text documents, best first."""
    resolved = await forward.resolve(request, registry, payload.model, ("rerank",))
    texts = [d if isinstance(d, str) else d.text for d in payload.documents]
    record = forward.record_of(request)
    record.set({"gateway.documents": len(texts), "reranker.top_k": payload.top_n or len(texts)})
    record.content("input", {"query": payload.query, "documents": texts})
    ranked, tokens = await rerank.score(proxy, resolved.model, payload.query, texts)
    record.usage({"prompt_tokens": tokens})
    record.content("output", [{"index": i, "relevance_score": s} for i, s in ranked])
    return RerankResponse(
        id=f"rerank-{uuid.uuid4().hex}",
        results=[
            RerankResult(
                index=index,
                relevance_score=value,
                document=TextDocument(text=texts[index]) if payload.return_documents else None,
            )
            for index, value in ranked[: payload.top_n]
        ],
        meta=RerankMeta(tokens=RerankTokens(input_tokens=tokens)),
    )
