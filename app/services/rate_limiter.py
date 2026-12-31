"""Requests and tokens per minute for each key label.

A bucket holds a minute's allowance and refills continuously. What a request costs in tokens is not
known until a model has answered, so an estimate is reserved when it arrives and the difference is
settled when its response ends. State is in memory: it belongs to one gateway process, is only
touched from its event loop, and starts full.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.core.catalogue import RateLimit
from app.services.errors import RateLimited

CHARS_PER_TOKEN = 4
IMAGE_TOKENS = 1024
"""Counted for an image or other inline file, whatever its size."""
UNSTATED_OUTPUT_TOKENS = 1024
"""Reserved for the answer of a request that does not say how long it may be."""
# The request fields whose content the model reads.
_PROMPT_FIELDS = (
    "messages",
    "tools",
    "prompt",
    "input",
    "state",
    "questions",
    "query",
    "documents",
)


@dataclass(frozen=True)
class Estimate:
    prompt: int
    output: int = 0

    @property
    def total(self) -> int:
        return self.prompt + self.output


def _positive(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _prompt_tokens(body: Mapping[str, Any]) -> int:
    chars = tokens = 0
    # A list, not recursion: the request may be nested as deeply as its sender likes.
    waiting = [body[field] for field in _PROMPT_FIELDS if field in body]
    while waiting:
        value = waiting.pop()
        if isinstance(value, str):
            if value.startswith("data:"):
                tokens += IMAGE_TOKENS
            else:
                chars += len(value)
        elif isinstance(value, Mapping):
            if value.get("type") == "image_url":  # its address says nothing about its cost
                tokens += IMAGE_TOKENS
            else:
                waiting.extend(value.values())
        elif isinstance(value, list):
            waiting.extend(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            tokens += 1  # prompts may be sent as token ids
    return tokens + math.ceil(chars / CHARS_PER_TOKEN)


def estimate(body: Mapping[str, Any], *, generates: bool) -> Estimate:
    """About how many tokens the request will use. ``generates``: the model writes an answer."""
    prompt = _prompt_tokens(body)
    if not generates:
        return Estimate(prompt)
    longest = _positive(body.get("max_completion_tokens")) or _positive(body.get("max_tokens"))
    answers = _positive(body.get("n")) or 1
    prompts = body.get("prompt")
    if isinstance(prompts, list) and prompts and isinstance(prompts[0], (str, list)):
        answers *= len(prompts)  # a batch: each prompt gets its own answer
    return Estimate(prompt, (longest or UNSTATED_OUTPUT_TOKENS) * answers)


class Bucket:
    def __init__(self, per_minute: int, clock: Callable[[], float]) -> None:
        self.limit = per_minute
        self._level = float(per_minute)
        self._clock = clock
        self._at = clock()

    @property
    def level(self) -> float:
        """What can be taken now; below zero after more was used than had been reserved."""
        now = self._clock()
        refilled = (now - self._at) * self.limit / 60
        self._level, self._at = min(float(self.limit), self._level + refilled), now
        return self._level

    def wait(self, amount: int) -> float:
        """Seconds until ``amount`` can be taken; 0 if it can now."""
        return max(0.0, (amount - self.level) * 60 / self.limit)

    def change(self, amount: int) -> None:
        """Take (negative) or give back (positive)."""
        self._level = min(float(self.limit), self.level + amount)

    @property
    def remaining(self) -> int:
        return max(0, math.floor(self.level))


@dataclass
class Reservation:
    """Tokens held for a request that is being served."""

    bucket: Bucket
    estimate: Estimate
    held: int

    def settle(self, used: int) -> None:
        """Replace what was held with what was used."""
        self.bucket.change(self.held - used)
        self.held = used


@dataclass(frozen=True)
class _Buckets:
    requests: Bucket | None
    tokens: Bucket | None

    def refusal(self, what: str, wait: float) -> RateLimited:
        seconds = max(1, math.ceil(wait))
        headers = {"Retry-After": str(seconds)}
        for name, bucket in (("Requests", self.requests), ("Tokens", self.tokens)):
            if bucket:
                headers[f"X-RateLimit-Limit-{name}"] = str(bucket.limit)
                headers[f"X-RateLimit-Remaining-{name}"] = str(bucket.remaining)
        return RateLimited(
            f"Rate limit reached: {what} per minute. Try again in {seconds} seconds.",
            headers=headers,
        )


class RateLimiter:
    """The limits of ``gateway.rate_limits``. A label that is not listed has none."""

    def __init__(
        self,
        limits: Mapping[str, RateLimit] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._buckets = {
            label: _Buckets(
                Bucket(limit.requests_per_minute, clock) if limit.requests_per_minute else None,
                Bucket(limit.tokens_per_minute, clock) if limit.tokens_per_minute else None,
            )
            for label, limit in (limits or {}).items()
        }

    def limits_tokens(self, label: str | None) -> bool:
        buckets = self._buckets.get(label or "")
        return bool(buckets and buckets.tokens)

    def count_request(self, label: str | None) -> None:
        """Take one request from the label's allowance, or raise ``RateLimited``."""
        buckets = self._buckets.get(label or "")
        if not buckets or not buckets.requests:
            return
        if wait := buckets.requests.wait(1):
            raise buckets.refusal("requests", wait)
        buckets.requests.change(-1)

    def reserve(self, label: str | None, expected: Estimate) -> Reservation | None:
        """Hold the tokens a request is expected to use, or raise ``RateLimited``."""
        buckets = self._buckets.get(label or "")
        if not buckets or not buckets.tokens:
            return None
        # A request larger than a whole minute's allowance takes all of it, and is not refused
        # for ever; what it really uses is taken when it ends.
        held = min(expected.total, buckets.tokens.limit)
        if wait := buckets.tokens.wait(held):
            raise buckets.refusal("tokens", wait)
        buckets.tokens.change(-held)
        return Reservation(buckets.tokens, expected, held)
