"""What Prometheus scrapes."""

import logging

import httpx
from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.deps import get_proxy, get_registry
from app.services.errors import ModelNotRunning, UnknownModel, UpstreamFailed
from app.services.registry import Registry
from app.services.reverse_proxy import Proxy, root_url

logger = logging.getLogger("uvicorn.error")  # the log the server prints
router = APIRouter()
# Under the scrape timeout of docker/observability/prometheus.yml.
_RELAY_TIMEOUT_S = 3.5


def without_stopped_scrapes(record: logging.LogRecord) -> bool:
    """A filter for the server's access log.

    Prometheus asks about every model on a socket, running or not, every few seconds; a line for
    each "not running" would bury the rest.
    """
    if not isinstance(record.args, tuple) or len(record.args) != 5:
        return True
    _, method, path, _, status = record.args
    return not (method == "GET" and str(path).startswith("/metrics/") and status == 503)


@router.get("/metrics", response_class=Response)
def metrics(request: Request) -> Response:
    registry = request.app.state.telemetry.registry
    return Response(generate_latest(registry), headers={"content-type": CONTENT_TYPE_LATEST})


@router.get("/metrics/{name}", response_class=Response)
async def model_metrics(
    name: str,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
) -> Response:
    """A model server's own ``/metrics``, for one that only the gateway can reach.

    ``name`` is the entry's. Reading it does not count as using the model.
    """
    model = registry.models.get(name)
    if model is None or model.runtime is None:
        raise UnknownModel(f"There is no local model '{name}'.")
    if not model.registered:
        raise ModelNotRunning(f"The model '{name}' is not running.")
    try:
        answer = await proxy.client.get(f"{root_url(model.url)}/metrics", timeout=_RELAY_TIMEOUT_S)
        answer.raise_for_status()
    except httpx.HTTPError as exc:
        logger.debug("The metrics of %s could not be read: %r", name, exc)
        raise UpstreamFailed("The model server's metrics could not be read.") from exc
    content_type = answer.headers.get("content-type", CONTENT_TYPE_LATEST)
    return Response(answer.content, headers={"content-type": content_type})
