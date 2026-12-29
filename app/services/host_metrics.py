"""Memory readings for ``/metrics``, taken in the background so a scrape never waits for them."""

from __future__ import annotations

import asyncio
import logging
import subprocess
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector

from app.aux_models.launcher import Launcher, LauncherError
from app.aux_models.memory import read_host_memory

logger = logging.getLogger(__name__)

INTERVAL_S = 5.0
_GIB = 2**30


@dataclass(frozen=True)
class Sample:
    available_bytes: float
    total_bytes: float
    gpu_processes: Mapping[tuple[str, str], float]
    """Bytes of GPU memory by ``(model, process_name)``; ``model`` is empty for other programs."""


def _output(command: list[str]) -> str | None:
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def parse_compute_apps(output: str) -> list[tuple[str, float, str]]:
    """``(pid, bytes, process name)`` from ``nvidia-smi``'s MiB; rows without a figure are left."""
    found = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) == 3 and parts[1].isdigit():
            name = PurePosixPath(parts[2]).name or parts[2]
            found.append((parts[0], float(parts[1]) * 2**20, name))
    return found


def container_pids() -> dict[str, str]:
    """The catalogue name behind each process of this project's running containers."""
    try:
        containers = Launcher().containers()
    except (LauncherError, OSError):
        return {}
    owners = {}
    for container in containers:
        if container.state != "running":
            continue
        listing = _output(["docker", "top", container.name, "-eo", "pid"]) or ""
        for line in listing.splitlines()[1:]:
            owners[line.strip()] = container.model_name
    return owners


def read_sample(
    run: Callable[[list[str]], str | None] = _output,
    owners: Callable[[], dict[str, str]] = container_pids,
    host: Callable[[], tuple[float, float]] = read_host_memory,
) -> Sample:
    available, total = host()
    query = ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name"]
    apps = parse_compute_apps(run([*query, "--format=csv,noheader,nounits"]) or "")
    used: dict[tuple[str, str], float] = {}
    if apps:
        owner = owners()
        for pid, size, process in apps:
            key = (owner.get(pid, ""), process)
            used[key] = used.get(key, 0.0) + size
    return Sample(available * _GIB, total * _GIB, used)


class MemoryMetrics(Collector):
    """The latest reading as gauges; none while it cannot be read."""

    def __init__(self, read: Callable[[], Sample] = read_sample) -> None:
        self._read = read
        self.sample: Sample | None = None

    def refresh(self) -> None:
        try:
            self.sample = self._read()
        except Exception:
            logger.exception("Could not read the memory figures")
            self.sample = None  # a figure that stopped moving would mislead

    async def run(self, interval_s: float = INTERVAL_S) -> None:
        while True:
            await asyncio.to_thread(self.refresh)
            await asyncio.sleep(interval_s)

    def collect(self) -> Iterator[Metric]:
        sample = self.sample
        if sample is None:
            return
        for name, text, value in (
            ("host_memory_available_bytes", "Memory available.", sample.available_bytes),
            ("host_memory_total_bytes", "Memory installed.", sample.total_bytes),
        ):
            yield GaugeMetricFamily(name, text, value=value)
        gpu = GaugeMetricFamily(
            "gpu_process_memory_bytes",
            "GPU memory held by a model's processes.",
            labels=("model", "process_name"),
        )
        for key, size in sample.gpu_processes.items():
            gpu.add_metric(key, size)
        yield gpu
