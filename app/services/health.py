"""Which model servers answer. Results are kept briefly, so a request does not probe every time."""

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import httpx

from app.core import unix_sockets

# Building a client loads the TLS certificates, which costs far more CPU than a probe does.
_CLIENT = httpx.Client(timeout=1, mounts=unix_sockets.mounts())


def answers(url: str) -> bool:
    try:
        return _CLIENT.get(url).status_code == 200
    except httpx.HTTPError:
        return False


class Prober:
    def __init__(
        self,
        get: Callable[[str], bool] = answers,
        *,
        ttl_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._get = get
        self._ttl_s = ttl_s
        self._clock = clock
        self._seen: dict[str, tuple[float, bool]] = {}
        self._locks: dict[str, threading.Lock] = {}

    def _stale(self, url: str) -> bool:
        seen = self._seen.get(url)
        return seen is None or self._clock() - seen[0] >= self._ttl_s

    def _probe(self, url: str) -> None:
        """Ask once: requests that arrive during a probe wait for its answer."""
        with self._locks.setdefault(url, threading.Lock()):
            if self._stale(url):
                now = self._clock()
                self._seen[url] = (now, self._get(url))

    def note(self, url: str, up: bool) -> None:
        """Record what is known without asking: a server just started or stopped."""
        self._seen[url] = (self._clock(), up)

    def alive(self, urls: Sequence[str]) -> list[bool]:
        """Whether each URL answers; stale ones are probed together."""
        stale = list({u for u in urls if self._stale(u)})
        if len(stale) == 1:
            self._probe(stale[0])
        elif stale:
            with ThreadPoolExecutor(max_workers=len(stale)) as pool:
                list(pool.map(self._probe, stale))
        return [self._seen[u][1] for u in urls]
