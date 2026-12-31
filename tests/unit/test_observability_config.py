"""The observability stack's files: pinned, on loopback, and in step with the catalogue."""

import json
import logging
import re
from typing import Any

import pytest
import yaml
from prometheus_client import CollectorRegistry, generate_latest

from app.api.metrics import without_stopped_scrapes
from app.core.catalogue import get_catalogue
from app.core.config import REPO_ROOT
from app.services.host_metrics import MemoryMetrics, Sample
from app.services.telemetry import Telemetry

STACK = REPO_ROOT / "docker" / "observability"


def _yaml(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((STACK / name).read_text())
    return loaded


def test_every_image_is_pinned_by_digest() -> None:
    for service in _yaml("compose.yml")["services"].values():
        assert re.search(r":[\w.-]+@sha256:[0-9a-f]{64}$", service["image"])


def test_nothing_listens_beyond_loopback() -> None:
    services = _yaml("compose.yml")["services"]
    for name, service in services.items():
        if service.get("network_mode") != "host":
            assert all(port.startswith("127.0.0.1:") for port in service["ports"]), name
    assert any(
        a.startswith("--web.listen-address=127.0.0.1:") for a in services["prometheus"]["command"]
    )
    assert services["grafana"]["environment"]["GF_SERVER_HTTP_ADDR"] == "127.0.0.1"


def test_prometheus_scrapes_the_catalogues_ports() -> None:
    catalogue = get_catalogue()
    jobs = {job["job_name"]: job for job in _yaml("prometheus.yml")["scrape_configs"]}

    assert jobs["gateway"]["static_configs"] == [
        {"targets": [f"127.0.0.1:{catalogue.gateway.port}"]}
    ]
    scraped = {
        target["labels"]["model"]: target["targets"]
        for target in jobs["model-servers"]["static_configs"]
    }
    served = {n: e for n, e in catalogue.models.items() if e.runtime in ("vllm", "sglang")}
    assert scraped == {
        name: [f"127.0.0.1:{entry.port}"] for name, entry in served.items() if not entry.unix_socket
    }
    # A server on a socket is read through the gateway.
    relayed = jobs["model-servers-via-gateway"]["static_configs"]
    assert relayed == [
        {
            "targets": [f"127.0.0.1:{catalogue.gateway.port}"],
            "labels": {"model": name, "__metrics_path__": f"/metrics/{name}"},
        }
        for name, entry in served.items()
        if entry.unix_socket
    ]


def test_the_dashboard_asks_for_metrics_that_exist() -> None:
    telemetry = Telemetry()
    record = telemetry.start("POST", "/chat/completions", {})
    record.served("small", "org/small", "chat")
    record.usage({"prompt_tokens": 1})
    record.first_token_at = record.started
    telemetry.finish(record, 200, ended=record.started)
    memory = MemoryMetrics(lambda: Sample(1.0, 2.0, {("small", "p"): 1.0}))
    memory.refresh()
    registry = CollectorRegistry()
    registry.register(memory)
    exposed = (generate_latest(telemetry.registry) + generate_latest(registry)).decode()

    dashboard = json.loads((STACK / "grafana/dashboards/gateway.json").read_text())
    expressions = " ".join(t["expr"] for p in dashboard["panels"] for t in p["targets"])
    ours = set(re.findall(r"\b(?:gateway|host|gpu)_\w+", expressions))

    assert ours
    for name in ours:
        assert re.search(rf"^{name}[ {{]", exposed, re.MULTILINE), name


@pytest.mark.parametrize(
    ("method", "path", "status", "logged"),
    [
        ("GET", "/metrics/embed-8b", 503, False),
        ("GET", "/metrics/embed-8b", 200, True),
        ("GET", "/metrics/embed-8b", 502, True),
        ("GET", "/metrics", 200, True),
        ("POST", "/v1/chat/completions", 503, True),
    ],
)
def test_only_scrapes_of_stopped_models_are_left_out_of_the_access_log(
    method: str, path: str, status: int, logged: bool
) -> None:
    args = ("127.0.0.1:5", method, path, "1.1", status)
    record = logging.LogRecord("uvicorn.access", 20, __file__, 1, "%s %s %s %s %d", args, None)
    assert without_stopped_scrapes(record) is logged
