"""The launch queue: first come, first served, and no ticket outlives its process."""

import os
from pathlib import Path

from app.aux_models.queue import Queue, process_alive


def test_tickets_keep_their_order_and_leave(tmp_path: Path) -> None:
    queue = Queue(tmp_path / "queue")
    with queue.lock():
        first = queue.join("a", 1, 2)
        second = queue.join("b", 3, 4)
    assert [t.name for t in queue.tickets()] == ["a", "b"] and first.number < second.number
    queue.leave(first)
    queue.leave(first)  # leaving twice is harmless
    assert queue.tickets() == [second] and second.pid == os.getpid()


def test_tickets_of_finished_processes_are_dropped(tmp_path: Path) -> None:
    living = {os.getpid()}
    queue = Queue(tmp_path, alive=living.__contains__)
    with queue.lock():
        queue.join("a", 1, 2)
    living.clear()
    assert queue.tickets() == [] and not list(tmp_path.glob("*.json"))


def test_a_damaged_ticket_is_passed_over(tmp_path: Path) -> None:
    queue = Queue(tmp_path)
    with queue.lock():
        queue.join("a", 1, 2)
    (tmp_path / "00000009.json").write_text("{")
    assert [t.name for t in queue.tickets()] == ["a"]


def test_process_alive() -> None:
    assert process_alive(os.getpid())
    assert not process_alive(2**22 + 12345)  # above the kernel's largest process id
