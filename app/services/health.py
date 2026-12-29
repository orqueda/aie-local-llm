"""Which model servers answer. Results are kept briefly, so a request does not probe every time."""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import httpx


def answers(url: str) -> bool:
    try:
        return httpx.get(url, timeout=1).status_code == 200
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

    def alive(self, urls: Sequence[str]) -> list[bool]:
        """Whether each URL answers; stale ones are probed together."""
        now = self._clock()
        stale = list(
            {u for u in urls if u not in self._seen or now - self._seen[u][0] >= self._ttl_s}
        )
        if stale:
            with ThreadPoolExecutor(max_workers=len(stale)) as pool:
                for url, result in zip(stale, pool.map(self._get, stale), strict=True):
                    self._seen[url] = (now, result)
        return [self._seen[u][1] for u in urls]
