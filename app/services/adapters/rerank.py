"""Reranking as one ``/classify`` call per document, so that the server renders its own template."""

from __future__ import annotations

import asyncio
import math
from typing import Any

from app.services.adapters.formats import classify_payload
from app.services.errors import UpstreamFailed
from app.services.registry import Model
from app.services.reverse_proxy import Proxy, root_url

IN_FLIGHT = 32


def relevance(logit: float) -> float:
    """The logistic function: a score from 0 to 1 that keeps the order of the model's raw score."""
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    return math.exp(logit) / (1 + math.exp(logit))


def _score(data: dict[str, Any]) -> tuple[float, int]:
    try:
        logit = float(data["data"][0]["probs"][0])
        tokens = int((data.get("usage") or {}).get("prompt_tokens") or 0)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise UpstreamFailed() from exc
    return logit, tokens


async def score(
    proxy: Proxy, model: Model, query: str, documents: list[str]
) -> tuple[list[tuple[int, float]], int]:
    """``(index, relevance)`` best first, and the input tokens used."""
    url = f"{root_url(model.url)}/classify"
    slots = asyncio.Semaphore(IN_FLIGHT)

    async def one(document: str) -> tuple[float, int]:
        async with slots:
            data, _ = await proxy.json(url, classify_payload(model.model, query, document))
        return _score(data)

    tasks = [asyncio.create_task(one(d)) for d in documents]
    try:
        scored = await asyncio.gather(*tasks)
    finally:
        # After a failure, the other pairs are not worth finishing.
        for task in tasks:
            task.cancel()
    ranked = sorted(enumerate(logit for logit, _ in scored), key=lambda item: -item[1])
    return [(i, relevance(logit)) for i, logit in ranked], sum(t for _, t in scored)
