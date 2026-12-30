"""How much memory is free, counting models that are running, loading or queued.

A model that has started has not necessarily taken all it will: what it has still to take is
subtracted from what the system reports as available. So is what queued launches will need, and a
reserve.

Where the GPU shares the host's memory there is one pool. Where the GPU has its own, a model's GPU
and host needs are checked against each separately.
"""

from __future__ import annotations

import itertools
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from bench.aux_identity import gpu_memory_mib


@dataclass(frozen=True)
class HostMemory:
    """GiB. ``gpus`` holds (free, total) of each GPU with memory of its own; empty when shared."""

    available: float
    total: float
    gpus: tuple[tuple[float, float], ...] = ()

    @property
    def gpu_total(self) -> float:
        """What a server's memory fraction is a fraction of."""
        return self.gpus[0][1] if self.gpus else self.total

    def free_as_measured(self, startup_gib: float) -> float:
        """What a server finds free once it has taken ``startup_gib``: SGLang's fraction is of this.

        Where the GPU has memory of its own, what the server takes first is the host's.
        """
        return self.gpus[0][0] if self.gpus else max(0.0, self.available - startup_gib)


def parse_gpu_memory(output: str) -> tuple[tuple[float, float], ...]:
    """``nvidia-smi``'s free and total MiB per GPU; ``[N/A]`` means the host's memory is used."""
    gpus = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            return ()
        gpus.append((int(parts[0]) / 1024, int(parts[1]) / 1024))
    return tuple(gpus)


def read_host_memory() -> tuple[float, float]:
    """GiB of host memory available and installed."""
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available, total = (int(fields[k].split()[0]) / 2**20 for k in ("MemAvailable", "MemTotal"))
    return available, total


def read_memory() -> HostMemory:
    available, total = read_host_memory()
    query = ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"]
    try:
        proc = subprocess.run(query, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return HostMemory(available, total)
    gpus = parse_gpu_memory(proc.stdout) if proc.returncode == 0 else ()
    return HostMemory(available, total, gpus)


def parse_memory_stat(text: str) -> float | None:
    """GiB a container holds for itself, from its cgroup's ``memory.stat``.

    Its page cache is left out, though ``docker stats`` counts it: the cached weight files are still
    part of the memory the system reports as available.
    """
    fields = dict(line.split(maxsplit=1) for line in text.splitlines() if " " in line)
    if "anon" not in fields:
        return None
    return (int(fields["anon"]) + int(fields.get("shmem", 0))) / 2**30


def container_usage(name: str) -> tuple[float | None, float | None]:
    """GPU and host GiB a container holds now; ``None`` where it cannot be read."""
    gpu = gpu_memory_mib(name)
    stat = ["docker", "exec", name, "cat", "/sys/fs/cgroup/memory.stat"]
    try:
        proc = subprocess.run(stat, capture_output=True, text=True, timeout=30, check=False)
        host = parse_memory_stat(proc.stdout) if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        host = None
    return (gpu / 1024 if gpu else None), host


@dataclass(frozen=True)
class Need:
    name: str
    gpu_gib: float
    host_gib: float
    min_gpu_gib: float | None = None

    @property
    def total(self) -> float:
        return self.gpu_gib + self.host_gib


@dataclass(frozen=True)
class Row:
    """One model of this project that holds or is about to take memory."""

    name: str
    state: str  # "running", "loading" or "queued"
    gpu_gib: float
    host_gib: float
    used_gpu: float = 0.0
    used_host: float = 0.0


@dataclass(frozen=True)
class Pool:
    """One stretch of memory: ``label`` is empty where the GPU shares the host's."""

    label: str
    available: float
    still_due: float
    queued: float
    reserve: float

    @property
    def free(self) -> float:
        return self.available - self.still_due - self.queued - self.reserve


def _amount(pool: str, gpu: float, host: float) -> float:
    return {"": gpu + host, "GPU": gpu, "host": host}[pool]


@dataclass(frozen=True)
class Account:
    memory: HostMemory
    reserve_gib: float
    rows: Sequence[Row] = ()

    def pools(self, stopped: Sequence[str] = ()) -> list[Pool]:
        """The memory as it is, or as it would be with the ``stopped`` models gone."""
        if self.memory.gpus:
            sizes = [("GPU", min(free for free, _ in self.memory.gpus), 0.0)]
            sizes.append(("host", self.memory.available, self.reserve_gib))
        else:
            sizes = [("", self.memory.available, self.reserve_gib)]
        pools = []
        for label, available, reserve in sizes:
            due = queued = 0.0
            for row in self.rows:
                planned = _amount(label, row.gpu_gib, row.host_gib)
                used = _amount(label, row.used_gpu, row.used_host)
                if row.name in stopped:
                    available += used
                elif row.state == "queued":
                    queued += planned
                else:
                    due += max(0.0, planned - used)
            pools.append(Pool(label, available, due, queued, reserve))
        return pools

    def shortfall(self, need: Need, stopped: Sequence[str] = ()) -> float:
        """GiB missing for ``need``; 0 if it fits."""
        return max(
            0.0,
            *(_amount(p.label, need.gpu_gib, need.host_gib) - p.free for p in self.pools(stopped)),
        )

    def to_stop(self, need: Need, limit: int = 3) -> list[tuple[str, ...]]:
        """The smallest sets of running or loading models whose stop makes room."""
        names = [row.name for row in self.rows if row.state != "queued"]
        for size in range(1, len(names) + 1):
            found = [
                chosen
                for chosen in itertools.combinations(names, size)
                if not self.shortfall(need, chosen)
            ]
            if found:
                return found[:limit]
        return []

    def table(self) -> list[str]:
        lines = []
        if self.rows:
            width = max(5, *(len(row.name) for row in self.rows))
            lines.append(
                f"{'model':{width}}  {'state':8}  {'planned':>8}  {'used now':>9}  "
                f"{'still due':>9}   (GiB)"
            )
            for row in self.rows:
                planned = row.gpu_gib + row.host_gib
                used = row.used_gpu + row.used_host
                due = "-" if row.state == "queued" else f"{max(0.0, planned - used):.1f}"
                lines.append(
                    f"{row.name:{width}}  {row.state:8}  {planned:8.1f}  {used:9.1f}  {due:>9}"
                )
            lines.append("")
        for pool in self.pools():
            prefix = f"{pool.label} " if pool.label else ""
            figures = [
                (f"{prefix}available now", pool.available),
                ("- still due", pool.still_due),
                ("- queued", pool.queued),
                ("- reserve", pool.reserve),
                (f"= {prefix}free for a new model", pool.free),
            ]
            lines += [f"{label:28}{value:7.1f}" for label, value in figures]
        return lines

    def verdict(self, needs: Sequence[Need]) -> list[str]:
        """Whether these models fit together, and what would make them fit."""
        names = " ".join(n.name for n in needs)
        need = Need(
            names, sum(n.gpu_gib for n in needs), sum(n.host_gib for n in needs)
        )  # min_gpu_gib is offered only for a single model
        verb = "needs" if len(needs) == 1 else "need"
        head = (
            f"{names} {verb} {need.total:.1f} GiB ({need.gpu_gib:g} GPU + {need.host_gib:g} host)"
        )
        short = self.shortfall(need)
        if not short:
            return [f"{head}: fits."]
        lines = [f"{head}: does not fit, short by {short:.1f} GiB."]
        options = []
        for chosen in self.to_stop(need):
            left = min(p.free for p in self.pools(chosen))
            options.append((f"down {' '.join(chosen)}", f"enough ({left:.1f} free)"))
        if len(needs) == 1 and (floor := needs[0].min_gpu_gib):
            # The most GPU memory that fits now, if it is still a useful amount.
            largest = int((needs[0].gpu_gib - short) * 10) / 10
            if largest >= floor:
                options.append((f"up {names} --memory {largest:g}", "less room for requests"))
        options.append((f"up {names} --force", "start anyway; it may fail or swap"))
        width = max(len(command) for command, _ in options)
        lines += [f"  {command:{width}}  {effect}" for command, effect in options]
        return lines
