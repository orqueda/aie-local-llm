"""First come, first served: one model loads at a time.

Each waiting launch is a small file holding its name, memory need and process id. A file whose
process is gone is dropped, so a closed terminal does not block the others.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass(frozen=True)
class Ticket:
    number: int
    name: str
    gpu_gib: float
    host_gib: float
    pid: int


class Queue:
    def __init__(self, directory: Path, *, alive: Callable[[int], bool] = process_alive) -> None:
        self.directory = directory
        self._alive = alive

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Held while reading the queue and acting on what it says."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / ".lock").open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _path(self, number: int) -> Path:
        return self.directory / f"{number:08d}.json"

    def tickets(self) -> list[Ticket]:
        """The waiting launches, first first."""
        found = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                ticket = Ticket(**json.loads(path.read_text()))
            except (OSError, ValueError, TypeError):
                continue  # being written, or gone
            if self._alive(ticket.pid):
                found.append(ticket)
            else:
                path.unlink(missing_ok=True)
        return found

    def join(self, name: str, gpu_gib: float, host_gib: float) -> Ticket:
        """Add to the end of the queue. Call with the lock held."""
        number = max((t.number for t in self.tickets()), default=0) + 1
        ticket = Ticket(number, name, gpu_gib, host_gib, os.getpid())
        partial = self.directory / f"{number:08d}.partial"
        partial.write_text(json.dumps(ticket.__dict__))
        partial.replace(self._path(number))
        return ticket

    def leave(self, ticket: Ticket) -> None:
        self._path(ticket.number).unlink(missing_ok=True)
