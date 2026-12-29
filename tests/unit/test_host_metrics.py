import subprocess

import pytest
from prometheus_client import CollectorRegistry, generate_latest

from app.aux_models.launcher import Container, LauncherError
from app.services.host_metrics import (
    MemoryMetrics,
    Sample,
    container_pids,
    parse_compute_apps,
    read_sample,
)

APPS = "101, 1024, VLLM::EngineCore\n102, 512, VLLM::EngineCore\n300, 8, /usr/lib/xorg/Xorg\n"
MIB = 2**20
MODULE = "app.services.host_metrics"


def test_rows_without_a_figure_are_left_out() -> None:
    found = parse_compute_apps(APPS + "400, [N/A], something\n\n")

    assert [(pid, size / MIB, name) for pid, size, name in found] == [
        ("101", 1024, "VLLM::EngineCore"),
        ("102", 512, "VLLM::EngineCore"),
        ("300", 8, "Xorg"),
    ]


def test_processes_are_summed_by_model() -> None:
    sample = read_sample(
        run=lambda command: APPS,
        owners=lambda: {"101": "small", "102": "small"},
        host=lambda: (2.0, 4.0),
    )

    assert (sample.available_bytes, sample.total_bytes) == (2 * 2**30, 4 * 2**30)
    assert sample.gpu_processes == {
        ("small", "VLLM::EngineCore"): 1536 * MIB,
        ("", "Xorg"): 8 * MIB,
    }


def test_without_a_gpu_only_the_host_is_reported() -> None:
    def owners() -> dict[str, str]:
        raise AssertionError("not needed")

    sample = read_sample(run=lambda command: None, owners=owners, host=lambda: (1.0, 2.0))

    assert sample.gpu_processes == {}


def _container(name: str, state: str) -> Container:
    return Container(f"aie-{name}", name, "org/x", "chat", "8000", "1", "1", state, "")


def test_processes_belong_to_their_running_containers(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [_container("small", "running"), _container("gone", "exited")]
    monkeypatch.setattr(f"{MODULE}.Launcher.containers", lambda self: found)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert command[:3] == ["docker", "top", "aie-small"]
        return subprocess.CompletedProcess(command, 0, stdout="PID\n 101\n102\n")

    monkeypatch.setattr(f"{MODULE}.subprocess.run", run)

    assert container_pids() == {"101": "small", "102": "small"}


def test_without_docker_no_process_has_an_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: object) -> list[Container]:
        raise LauncherError("no docker")

    monkeypatch.setattr(f"{MODULE}.Launcher.containers", fail)

    assert container_pids() == {}


def test_a_reading_that_fails_is_not_reported_as_the_last_one() -> None:
    readings: list[Sample | Exception] = [Sample(1.0, 2.0, {}), OSError("gone")]

    def read() -> Sample:
        reading = readings.pop(0)
        if isinstance(reading, Exception):
            raise reading
        return reading

    metrics = MemoryMetrics(read)
    registry = CollectorRegistry()
    registry.register(metrics)
    assert b"host_memory" not in generate_latest(registry)

    metrics.refresh()
    assert b"host_memory_total_bytes 2.0" in generate_latest(registry)

    metrics.refresh()
    assert b"host_memory" not in generate_latest(registry)
