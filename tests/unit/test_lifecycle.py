"""Starting on request and making room, against a fake launcher."""

import asyncio
import threading
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from app.aux_models.launcher import LauncherError
from app.aux_models.memory import Account, HostMemory, Need, Row
from app.core.catalogue import Catalogue
from app.services.errors import CannotStart, CannotStop, ModelBusy, ModelStarting
from app.services.lifecycle import Lifecycle, choose
from tests.fake_launcher import FakeLauncher, entry


def catalogue(**gateway: Any) -> Catalogue:
    return Catalogue.model_validate(
        {
            "memory": {"reserve_gib": 8},
            "gateway": {"port": 9100, **gateway},
            "models": {
                "a": entry(8001, 40, auto_start=True),
                "b": entry(8002, 40, auto_start=True),
                "c": entry(8003, 40, auto_start=True),
                "big": entry(8004, 90, auto_start=True),
                "manual": entry(8005, 40),
            },
        }
    )


class World:
    """A lifecycle with a clock that the test sets."""

    def __init__(self, **gateway: Any) -> None:
        self.now = 0.0
        self.noted: list[tuple[str, bool]] = []
        self.launcher = FakeLauncher(catalogue(**gateway))
        self.lifecycle = Lifecycle(
            self.launcher.catalogue,
            self.launcher,  # type: ignore[arg-type]
            note=lambda name, up: self.noted.append((name, up)),
            clock=lambda: self.now,
        )

    def use(self, name: str, at: float) -> None:
        self.now = at
        release = self.lifecycle.acquire(name)
        assert release
        release()

    def start(self, name: str) -> None:
        asyncio.run(self.lifecycle.ensure(name))


def refused(world: World, name: str) -> CannotStart:
    with pytest.raises(CannotStart) as caught:
        world.start(name)
    return caught.value


def test_ten_requests_that_arrive_together_start_the_model_once() -> None:
    world = World()
    world.launcher.release.clear()

    async def ask() -> None:
        requests = [asyncio.create_task(world.lifecycle.ensure("a")) for _ in range(10)]
        await asyncio.sleep(0.05)
        assert not any(r.done() for r in requests)
        world.launcher.release.set()
        await asyncio.gather(*requests)

    asyncio.run(ask())
    assert world.launcher.ups == ["a"]
    assert world.noted == [("a", True)]


def test_a_request_stops_waiting_but_the_load_goes_on() -> None:
    world = World(startup_timeout_seconds=0.05)
    world.launcher.release.clear()

    async def ask() -> None:
        with pytest.raises(ModelStarting) as caught:
            await world.lifecycle.ensure("a")
        assert caught.value.status_code == 503
        assert caught.value.headers == {"Retry-After": "30"}
        world.launcher.release.set()
        await world.lifecycle.ensure("a")

    asyncio.run(ask())
    assert world.launcher.ups == ["a"]
    assert world.launcher.running == {"a": "gateway"}


def test_a_failed_start_is_not_retried_at_once_and_keeps_its_detail_to_the_log() -> None:
    world = World()
    world.launcher.fails.add("a")
    error = refused(world, "a")
    assert error.code == "model_start_failed"
    assert "secret detail" not in error.message
    refused(world, "a")
    assert world.launcher.ups == ["a"]
    world.now = 61
    refused(world, "a")
    assert world.launcher.ups == ["a", "a"]


def test_a_model_that_would_need_a_download_is_not_started() -> None:
    world = World()
    world.launcher.lacking["a"] = "its weights are not all in the cache"
    error = refused(world, "a")
    assert error.code == "model_not_available"
    assert "not all in the cache" in error.message and "fetch a" in error.message
    assert world.launcher.ups == []
    world.launcher.lacking.clear()
    world.start("a")  # looked at again at once
    assert world.launcher.ups == ["a"]


def test_a_model_already_loading_is_waited_for() -> None:
    world = World()
    world.launcher.running["a"] = ""
    world.launcher.loading.add("a")
    world.start("a")
    assert world.launcher.waits == ["fake-a"] and world.launcher.ups == []


def test_a_model_queued_by_hand_is_left_to_that_launch() -> None:
    world = World()
    world.launcher.waiting.add("a")
    with pytest.raises(ModelStarting):
        world.start("a")
    assert world.launcher.ups == []


def test_room_is_made_by_stopping_the_least_recently_used() -> None:
    world = World()
    world.launcher.running.update({"a": "gateway", "b": "gateway"})
    world.use("b", 10)
    world.use("a", 20)
    world.now = 2000
    world.start("c")
    assert world.launcher.downs == ["b"] and world.launcher.ups == ["c"]
    assert world.noted == [("b", False), ("c", True)]


def test_nothing_is_stopped_when_the_model_fits() -> None:
    world = World()
    world.launcher.running["a"] = "gateway"
    world.now = 2000
    world.start("b")
    assert world.launcher.downs == []


def _hold(world: World) -> None:
    assert world.lifecycle.acquire("a")  # never released


def _just_used(world: World) -> None:
    world.use("a", 1990)
    world.now = 2000


KEEPS: dict[str, Callable[[World], object]] = {
    "a request is in flight here": _hold,
    "started by hand": lambda w: w.launcher.running.update(a=""),
    "still loading": lambda w: w.launcher.loading.add("a"),
    "used a moment ago": _just_used,
}


@pytest.mark.parametrize("why", KEEPS)
def test_a_model_is_not_stopped_when(why: str) -> None:
    world = World()
    world.launcher.running.update({"a": "gateway", "manual": "gateway"})
    world.now = 2000
    KEEPS[why](world)
    error = refused(world, "b")
    assert error.code == "insufficient_memory"
    assert "does not fit" in error.message and "20.0 GiB is free" in error.message
    assert world.launcher.downs == [] and world.launcher.ups == []


def test_nothing_is_stopped_when_that_would_not_make_enough_room() -> None:
    world = World()
    # "manual" may not be stopped, and without "a" alone "big" still does not fit.
    world.launcher.running.update({"a": "gateway", "manual": ""})
    world.now = 2000
    assert refused(world, "big").code == "insufficient_memory"
    assert world.launcher.downs == []


def test_a_model_just_started_is_not_stopped_for_the_next() -> None:
    world = World()
    world.launcher.running["manual"] = ""
    world.start("a")
    assert refused(world, "b").code == "insufficient_memory"
    world.now = 901
    world.start("b")
    assert world.launcher.downs == ["a"]


def test_choose_takes_no_more_than_needed() -> None:
    rows = [Row(n, "running", gib, 0, gib, 0) for n, gib in (("small", 5), ("large", 50))]
    account = Account(HostMemory(20, 100), 8, rows)
    assert choose(account, Need("new", 10, 0), ["small"]) == []
    # "small" was used longest ago, but stopping "large" alone is enough.
    assert choose(account, Need("new", 40, 0), ["small", "large"]) == ["large"]
    assert choose(account, Need("new", 65, 0), ["small", "large"]) == ["small", "large"]
    assert choose(account, Need("new", 80, 0), ["small", "large"]) is None


def test_who_may_start_what() -> None:
    lifecycle = World().lifecycle
    assert lifecycle.may_start("a", True)
    assert not lifecycle.may_start("a", False)
    assert not lifecycle.may_start("manual", True)
    switched_on = World(auto_start=True).lifecycle
    assert switched_on.may_start("a", False)
    assert not switched_on.may_start("manual", False)
    assert not Lifecycle().may_start("a", True)


def test_what_a_missing_model_needs() -> None:
    world = World()
    world.launcher.running["a"] = "gateway"
    assert world.lifecycle.memory_note("b") == " It needs 40.0 GiB and 60.0 GiB is free."
    assert Lifecycle().memory_note("b") == ""


def test_a_model_being_stopped_cannot_be_taken() -> None:
    world = World()
    world.launcher.running.update({"a": "gateway", "b": "gateway"})
    world.now = 2000
    seen = []
    original = world.launcher.down

    def down(names: list[str]) -> list[str]:
        seen.append((world.lifecycle.stopping("a"), world.lifecycle.acquire("a")))
        return original(names)

    world.launcher.down = down  # type: ignore[method-assign,assignment]
    world.start("c")
    assert seen == [(True, None)]
    assert world.lifecycle.acquire("a")


def test_a_request_to_stop_takes_a_model_in_use_or_started_by_hand() -> None:
    world = World()
    world.launcher.running.update(a="", b="gateway")
    assert world.lifecycle.acquire("a")
    assert asyncio.run(world.lifecycle.stop(["a", "c"])) == ["a"]
    assert world.launcher.downs == ["a"]
    assert world.noted == [("a", False)]
    assert not world.lifecycle.stopping("a")


def test_a_model_the_gateway_is_starting_is_not_stopped() -> None:
    world = World()
    world.launcher.release.clear()

    async def ask() -> None:
        starting = asyncio.create_task(world.lifecycle.ensure("a"))
        await asyncio.sleep(0.05)
        with pytest.raises(ModelBusy) as caught:
            await world.lifecycle.stop(["a"])
        assert caught.value.status_code == 409
        world.launcher.release.set()
        await starting
        assert await world.lifecycle.stop(["a"]) == ["a"]

    asyncio.run(ask())


def test_a_model_being_stopped_is_neither_started_nor_stopped_again() -> None:
    world = World()
    world.launcher.running["a"] = ""
    going = threading.Event()
    stop = world.launcher.down

    def slow_down(names: Sequence[str]) -> list[str]:
        assert going.wait(10), "a stop was never released"
        return stop(names)

    world.launcher.down = slow_down  # type: ignore[method-assign]

    async def ask() -> None:
        first = asyncio.create_task(world.lifecycle.stop(["a"]))
        await asyncio.sleep(0.05)
        assert world.lifecycle.acquire("a") is None
        with pytest.raises(ModelBusy):
            await world.lifecycle.ensure("a")
        with pytest.raises(ModelBusy):
            await world.lifecycle.stop(["a"])
        going.set()
        assert await first == ["a"]

    asyncio.run(ask())
    assert world.launcher.ups == []


def test_a_stop_that_fails_keeps_its_detail_to_the_log() -> None:
    world = World()
    world.launcher.running["a"] = ""

    def broken(names: Sequence[str]) -> list[str]:
        raise LauncherError("secret detail")

    world.launcher.down = broken  # type: ignore[method-assign]
    with pytest.raises(CannotStop) as caught:
        asyncio.run(world.lifecycle.stop(["a"]))
    assert "secret" not in caught.value.message and not world.lifecycle.stopping("a")


def test_a_gateway_without_a_launcher_stops_nothing() -> None:
    with pytest.raises(CannotStop):
        asyncio.run(Lifecycle().stop(["a"]))


def test_a_commanded_stop_clears_a_failed_start() -> None:
    world = World()
    world.launcher.fails.add("a")
    refused(world, "a")
    world.launcher.fails.clear()
    world.launcher.running["a"] = ""
    asyncio.run(world.lifecycle.stop(["a"]))
    world.start("a")
    assert world.launcher.ups == ["a", "a"]
