"""Starting a model for a request that asks, and stopping idle ones to make room for it.

A model is started through the launcher, so its memory check and queue apply, and nothing is
downloaded. Only containers the gateway started itself are ever stopped, and only idle ones.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from app.aux_models.config import Server, resolve
from app.aux_models.launcher import Launcher, LauncherError
from app.aux_models.memory import Account, Need
from app.core.catalogue import Catalogue
from app.services.errors import CannotStart, GatewayError, ModelStarting
from app.services.reverse_proxy import root_url

logger = logging.getLogger(__name__)

STARTED_BY = "gateway"
RETRY_AFTER_S = 30
# How long a load is followed, longer than any request waits for it.
_LOAD_TIMEOUT_S = 3600.0
# After a failed start, requests get the same answer for this long instead of another try.
_FAILURE_COOLDOWN_S = 60.0
_NOTE_TTL_S = 5.0
# The requests a server says it is working on or holding.
_REQUEST_METRICS = {
    "vllm": ("vllm:num_requests_running", "vllm:num_requests_waiting"),
    "sglang": ("sglang:num_running_reqs", "sglang:num_queue_reqs"),
}
_GONE = ("exited", "dead")


def requests_in_server(url: str, runtime: str | None) -> float | None:
    """Requests in a model server, from its ``/metrics``; ``None`` if it does not say.

    Clients that call the server's own port are seen here, and only here.
    """
    names = _REQUEST_METRICS.get(runtime or "")
    if not names:
        return None
    try:
        response = httpx.get(f"{root_url(url)}/metrics", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    total, seen = 0.0, set()
    for line in response.text.splitlines():
        for name in names:
            if line.startswith((f"{name}{{", f"{name} ")):
                total += float(line.rsplit(" ", 1)[1])
                seen.add(name)
    return total if len(seen) == len(names) else None


def choose(account: Account, need: Need, candidates: Sequence[str]) -> list[str] | None:
    """The models to stop so that ``need`` fits, of ``candidates``, least recently used first.

    Empty if it fits already, ``None`` if stopping all of them would not be enough.
    """
    chosen: list[str] = []
    for name in candidates:
        if not account.shortfall(need, chosen):
            break
        chosen.append(name)
    if account.shortfall(need, chosen):
        return None
    # A later, larger model may have made an earlier choice unnecessary.
    for name in reversed(list(chosen)):
        rest = [other for other in chosen if other != name]
        if not account.shortfall(need, rest):
            chosen = rest
    return chosen


async def _off_loop(function: Callable[..., Any], *args: Any) -> Any:
    """Run a blocking call in a thread that does not hold up the gateway's shutdown."""
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()

    def settle(result: Any, error: BaseException | None) -> None:
        if future.done():
            return
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)

    def run() -> None:
        result, error = None, None
        try:
            result = function(*args)
        except BaseException as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(settle, result, error)
        except RuntimeError:
            pass  # the loop has closed

    threading.Thread(target=run, daemon=True).start()
    return await future


def _still_loading(name: str) -> ModelStarting:
    return ModelStarting(
        f"'{name}' is still loading. Try again shortly.",
        headers={"Retry-After": str(RETRY_AFTER_S)},
    )


class Lifecycle:
    """What the gateway started, what is in use, and the starts in progress.

    Without a launcher it starts nothing. All of its state is changed on the event loop.
    """

    def __init__(
        self,
        catalogue: Catalogue | None = None,
        launcher: Launcher | None = None,
        *,
        note: Callable[[str, bool], None] = lambda name, up: None,
        requests: Callable[[str, str | None], float | None] = requests_in_server,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._catalogue = catalogue
        self._launcher = launcher if catalogue else None
        self._note = note
        self._requests = requests
        self._clock = clock
        # A model found running is taken to have been used when the gateway started.
        self._born = clock()
        self._last_used: dict[str, float] = {}
        self._in_flight: Counter[str] = Counter()
        self._waiting: Counter[str] = Counter()
        self._stopping: set[str] = set()
        self._starts: dict[str, asyncio.Task[None]] = {}
        self._failed: dict[str, tuple[float, GatewayError]] = {}
        self._notes: dict[str, tuple[float, str]] = {}
        self._one_start = asyncio.Lock()

    def may_start(self, name: str, asked: bool) -> bool:
        """Whether a request for this stopped model starts it."""
        if self._launcher is None or self._catalogue is None:
            return False
        entry = self._catalogue.models.get(name)
        return bool(entry and entry.auto_start and (asked or self._catalogue.gateway.auto_start))

    def stopping(self, name: str) -> bool:
        return name in self._stopping

    def close(self) -> None:
        """Stop following the starts in progress; a container already started keeps loading."""
        for task in self._starts.values():
            task.cancel()

    def acquire(self, name: str) -> Callable[[], None] | None:
        """Mark the model in use until the returned function is called.

        ``None`` if it is being stopped.
        """
        if name in self._stopping:
            return None
        self._in_flight[name] += 1
        self._last_used[name] = self._clock()
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                self._in_flight[name] -= 1
                self._last_used[name] = self._clock()

        return release

    # ------------------------------------------------------------------------------------------
    # Starting
    # ------------------------------------------------------------------------------------------

    async def ensure(self, name: str) -> None:
        """Return once the model is ready. Requests that arrive during its start share it."""
        assert self._catalogue is not None
        failed = self._failed.get(name)
        if failed and self._clock() - failed[0] < _FAILURE_COOLDOWN_S:
            raise failed[1]
        task = self._starts.get(name)
        if task is None:
            task = asyncio.create_task(self._start(name))
            self._starts[name] = task
            task.add_done_callback(lambda done: self._finished(name, done))
        # A model that requests are waiting for is in use.
        self._waiting[name] += 1
        try:
            # The load goes on for the others if this request stops waiting.
            await asyncio.wait_for(
                asyncio.shield(task), self._catalogue.gateway.startup_timeout_seconds
            )
        except TimeoutError:
            raise _still_loading(name) from None
        finally:
            self._waiting[name] -= 1

    def _finished(self, name: str, task: asyncio.Task[None]) -> None:
        self._starts.pop(name, None)
        if task.cancelled():
            return
        error = task.exception()
        # A lack of memory or of files is looked at again next time; a failed load is not.
        if isinstance(error, CannotStart) and error.code == CannotStart.code:
            self._failed[name] = (self._clock(), error)

    async def _start(self, name: str) -> None:
        launcher = self._launcher
        assert launcher is not None
        try:
            # One at a time: each start sees the memory the last one took. A model is also
            # stopped under this lock, so its container is gone by the time it is looked for.
            async with self._one_start:
                found = await _off_loop(launcher.containers, [name])
                loading = [c for c in found if c.state not in _GONE]
                if not loading:
                    await self._launch(name)
            if loading:  # started by hand, or before the gateway was restarted
                await _off_loop(
                    launcher.wait, loading[0].name, int(loading[0].port), _LOAD_TIMEOUT_S
                )
        except GatewayError:
            raise
        except Exception as exc:
            logger.error("Starting %s failed: %s", name, exc)
            raise CannotStart(f"'{name}' could not be started; see the gateway's log.") from exc
        self._failed.pop(name, None)
        self._last_used[name] = self._clock()
        self._note(name, True)

    async def _launch(self, name: str) -> None:
        launcher, catalogue = self._launcher, self._catalogue
        assert launcher is not None and catalogue is not None

        def plan() -> tuple[Server, str | None]:
            # The catalogue alone: variables that override it apply to starts by hand.
            server = launcher.sized(resolve(catalogue, name))
            return server, launcher.missing(server)

        server, missing = await _off_loop(plan)
        if missing:
            raise CannotStart(
                f"'{name}' is not started on request: {missing}. Start it once by hand: "
                f"uv run python -m app.aux_models up {name}",
                code="model_not_available",
            )
        if name in await _off_loop(launcher.queued):
            raise _still_loading(name)  # by hand: its turn will come
        await self._make_room(server)
        logger.info("Starting %s for a request", name)
        await _off_loop(lambda: launcher.up([server], timeout_s=_LOAD_TIMEOUT_S))

    # ------------------------------------------------------------------------------------------
    # Making room
    # ------------------------------------------------------------------------------------------

    def _idle_since(self, name: str) -> float | None:
        """When an unused model was last used; ``None`` while it is in use or not long idle."""
        assert self._catalogue is not None
        used = self._last_used.get(name, self._born)
        idle = self._clock() - used >= self._catalogue.gateway.idle_eviction_seconds
        busy = self._in_flight[name] or self._waiting[name]
        return used if idle and not busy else None

    def _stoppable(self, but: str) -> list[str]:
        """Models this gateway started that are ready and have no request in their server."""
        launcher, catalogue = self._launcher, self._catalogue
        assert launcher is not None and catalogue is not None
        found = []
        for container in launcher.containers():
            name = container.model_name
            entry = catalogue.models.get(name)
            if name == but or not entry or not entry.auto_start:
                continue
            if container.started_by != STARTED_BY or self._idle_since(name) is None:
                continue
            if launcher.state(container) != "running":
                continue
            url = f"http://127.0.0.1:{container.port}/v1"
            if self._requests(url, entry.runtime) == 0:  # unknown counts as busy
                found.append(name)
        return found

    async def _make_room(self, server: Server) -> None:
        launcher = self._launcher
        assert launcher is not None and server.gpu_gib is not None
        need = Need(server.name, server.gpu_gib, server.host_gib)
        account: Account = await _off_loop(launcher.account)
        if not account.shortfall(need):
            return
        stoppable = await _off_loop(self._stoppable, server.name)
        # No await from here to the mark below, so no request can slip in between.
        since = {name: self._idle_since(name) for name in stoppable}
        idle = sorted((n for n in stoppable if since[n] is not None), key=lambda n: since[n] or 0)
        chosen = choose(account, need, idle)
        if chosen is None:
            free = min(pool.free for pool in account.pools())
            raise CannotStart(
                f"'{server.name}' does not fit: it needs {need.total:.1f} GiB and {free:.1f} GiB "
                "is free. No idle model that the gateway started would make enough room.",
                code="insufficient_memory",
            )
        self._stopping.update(chosen)
        try:
            logger.info("Stopping %s to make room for %s", ", ".join(chosen), server.name)
            await _off_loop(launcher.down, chosen)
        finally:
            for name in chosen:
                self._note(name, False)
            self._stopping.difference_update(chosen)

    # ------------------------------------------------------------------------------------------
    # Saying why a model is not there
    # ------------------------------------------------------------------------------------------

    def memory_note(self, name: str) -> str:
        """What the model needs and what is free. Blocks: it asks docker."""
        if self._launcher is None or self._catalogue is None:
            return ""
        entry = self._catalogue.models.get(name)
        if not entry or not entry.memory:
            return ""
        kept = self._notes.get(name)
        if kept and self._clock() - kept[0] < _NOTE_TTL_S:
            return kept[1]
        need = entry.memory.gpu_gib + entry.memory.host_gib
        try:
            free = min(pool.free for pool in self._launcher.account().pools())
        except (LauncherError, OSError):
            return ""
        text = f" It needs {need:.1f} GiB and {max(0.0, free):.1f} GiB is free."
        self._notes[name] = (self._clock(), text)
        return text
