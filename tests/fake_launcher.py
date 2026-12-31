"""A stand-in for the launcher and its memory: no docker, model or GPU."""

import dataclasses
import threading
from collections.abc import Callable, Sequence
from typing import Any

from app.aux_models.config import Server
from app.aux_models.launcher import Container, LauncherError
from app.aux_models.memory import Account, HostMemory, Row
from app.core.catalogue import Catalogue

IMAGE = "example/server@sha256:" + "0" * 64
TOTAL_GIB = 108.0
"""With 8 GiB reserved, 100 GiB can be planned."""


def entry(port: int, gib: float, role: str = "chat", **extra: Any) -> dict[str, Any]:
    """A launchable entry that takes ``gib`` of memory."""
    kind = {"chat": "chat", "embed": "embeddings"}[role]
    return {
        "description": "A fake model.",
        "role": role,
        "kind": kind,
        "model": f"org/model-{port}",
        "runtime": "vllm",
        "image": IMAGE,
        "port": port,
        "max_model_len": 1024,
        "memory": {"gpu_gib": gib - 1, "host_gib": 1},
        **extra,
    }


def container(
    catalogue: Catalogue, name: str, started_by: str = "", port: int | None = None
) -> Container:
    """The running container of an entry."""
    item = catalogue.models[name]
    return Container(
        f"fake-{name}",
        name,
        item.served_model,
        item.role,
        str(port or item.port),
        "0",
        "0",
        "running",
        "",
        started_by,
        item.runtime or "",
    )


class FakeLauncher:
    """Keeps a list of containers whose memory is all taken."""

    def __init__(
        self,
        catalogue: Catalogue,
        *,
        on_up: Callable[[str], None] = lambda name: None,
        on_down: Callable[[str], None] = lambda name: None,
    ) -> None:
        self.catalogue = catalogue
        self.running: dict[str, str] = {}
        """Name to the label of who started it."""
        self.loading: set[str] = set()
        self.lacking: dict[str, str] = {}
        self.waiting: set[str] = set()
        """Queued by hand."""
        self.fails: set[str] = set()
        self.ups: list[str] = []
        self.downs: list[str] = []
        self.waits: list[str] = []
        self.release = threading.Event()
        """Loads finish only while this is set."""
        self.release.set()
        self._on_up, self._on_down = on_up, on_down

    def containers(self, names: Sequence[str] | None = None) -> list[Container]:
        return [
            container(self.catalogue, name, started_by)
            for name, started_by in self.running.items()
            if names is None or name in names
        ]

    def state(self, found: Container) -> str:
        return "loading" if found.model_name in self.loading else "running"

    def queued(self) -> set[str]:
        return self.waiting

    def account(self) -> Account:
        rows = []
        for name in self.running:
            memory = self.catalogue.models[name].memory
            assert memory
            gpu, host = memory.gpu_gib, memory.host_gib
            rows.append(Row(name, "running", gpu, host, gpu, host))
        used = sum(row.gpu_gib + row.host_gib for row in rows)
        return Account(HostMemory(TOTAL_GIB - used, TOTAL_GIB), 8.0, rows)

    def sized(self, server: Server) -> Server:
        return dataclasses.replace(server, gpu_memory_utilization="0.1")

    def missing(self, server: Server) -> str | None:
        return self.lacking.get(server.name)

    def up(self, servers: Sequence[Server], *, timeout_s: float) -> None:
        for server in servers:
            self.ups.append(server.name)
            assert self.release.wait(10), "a load was never released"
            if server.name in self.fails:
                raise LauncherError(f"{server.name} exited before it was ready: secret detail")
            self.running[server.name] = "gateway"
            self._on_up(server.name)

    def down(self, names: Sequence[str]) -> list[str]:
        for name in names:
            self.downs.append(name)
            del self.running[name]
            self._on_down(name)
        return list(names)

    def wait(self, name: str, at: int | str, timeout_s: float) -> float:
        self.waits.append(name)
        self.loading.clear()
        return 1.0
