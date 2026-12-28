"""The memory accounts: what is free, what fits, and what would make room."""

import subprocess

import pytest

from app.aux_models import memory
from app.aux_models.memory import (
    Account,
    HostMemory,
    Need,
    Row,
    parse_gpu_memory,
    parse_memory_stat,
)

GEMMA = Need("gemma-4-26b", 30, 8, min_gpu_gib=25)


def shared(available: float, *rows: Row) -> Account:
    return Account(HostMemory(available, 121.7), 8, rows)


def busy() -> Account:
    """A model running in full, one still growing, one loading and one queued."""
    return shared(
        44,
        Row("qwen3.5-9b", "running", 35, 5, 35, 5),
        Row("embed-8b", "running", 25, 4.5, 19, 4),
        Row("rerank-8b", "loading", 22, 4.5, 6, 2),
        Row("parse", "queued", 4.5, 4),
    )


def test_growth_queue_and_reserve_come_off_what_is_available() -> None:
    [pool] = busy().pools()
    assert (pool.available, pool.still_due, pool.queued, pool.reserve) == (44, 25, 8.5, 8)
    assert pool.free == 2.5


def test_using_more_than_planned_is_not_counted_twice() -> None:
    [pool] = shared(50, Row("a", "running", 10, 1, 20, 2)).pools()
    assert pool.still_due == 0 and pool.free == 42


def test_stopping_a_model_frees_the_larger_of_its_plan_and_its_use() -> None:
    account = busy()
    assert account.pools(["qwen3.5-9b"])[0].free == 42.5
    assert account.pools(["embed-8b", "rerank-8b"])[0].free == 58.5


def test_the_smallest_sets_that_make_room_leave_out_queued_models() -> None:
    account = busy()
    assert account.shortfall(GEMMA) == 35.5
    assert account.to_stop(GEMMA) == [("qwen3.5-9b",)]
    assert account.to_stop(Need("big", 45, 5)) == [
        ("qwen3.5-9b", "embed-8b"),
        ("qwen3.5-9b", "rerank-8b"),
        ("embed-8b", "rerank-8b"),
    ]
    assert account.to_stop(Need("huge", 500, 0)) == []


def test_verdict_names_what_to_stop_and_a_smaller_setting() -> None:
    text = "\n".join(shared(42, Row("a", "running", 10, 0, 10, 0)).verdict([GEMMA]))
    assert "does not fit, short by 4.0 GiB" in text
    assert "down a" in text and "up gemma-4-26b --memory 26" in text and "--force" in text
    smaller = "\n".join(shared(30).verdict([GEMMA]))
    assert "--memory" not in smaller  # 14 GiB would be below the model's minimum
    assert shared(115).verdict([GEMMA]) == ["gemma-4-26b needs 38.0 GiB (30 GPU + 8 host): fits."]


def test_a_gpu_with_its_own_memory_is_checked_apart_from_the_host() -> None:
    host_memory = HostMemory(available=200, total=256, gpus=((40, 48),))
    account = Account(host_memory, 8, [Row("a", "loading", 20, 30, 5, 10)])
    gpu, host = account.pools()
    assert (gpu.label, gpu.free, host.label, host.free) == ("GPU", 25, "host", 172)
    assert account.shortfall(Need("m", 24, 100)) == 0
    assert account.shortfall(Need("m", 30, 1)) == 5  # plenty of host memory does not help
    assert account.shortfall(Need("m", 1, 180)) == 8
    assert "GPU free for a new model" in "\n".join(account.table())
    assert host_memory.gpu_total == 48 and HostMemory(1, 2).gpu_total == 2


@pytest.mark.parametrize(
    ("output", "gpus"),
    [
        ("[N/A], [N/A]\n", ()),
        ("", ()),
        ("1024, 2048\n512, 2048\n", ((1.0, 2.0), (0.5, 2.0))),
    ],
)
def test_gpu_memory_is_read_or_taken_as_shared(
    output: str, gpus: tuple[tuple[float, float], ...]
) -> None:
    assert parse_gpu_memory(output) == gpus


def test_a_containers_page_cache_is_not_counted_as_used() -> None:
    stat = "anon 5368709120\nfile 14495514624\nshmem 268435456\nactive_file 13958643712\n"
    assert parse_memory_stat(stat) == 5.25
    assert parse_memory_stat("") is None


@pytest.mark.parametrize(("code", "host"), [(0, 2.0), (1, None)])
def test_container_usage_reads_the_containers_own_memory_stat(
    monkeypatch: pytest.MonkeyPatch, code: int, host: float | None
) -> None:
    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args == ["docker", "exec", "m", "cat", "/sys/fs/cgroup/memory.stat"]
        return subprocess.CompletedProcess(args, code, "anon 2147483648\n", "")

    monkeypatch.setattr(memory, "gpu_memory_mib", lambda name: 3072)
    monkeypatch.setattr(subprocess, "run", run)
    assert memory.container_usage("m") == (3.0, host)
