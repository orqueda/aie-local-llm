"""Buckets, estimates and reservations, against a clock the tests move."""

from typing import Any

import pytest

from app.core.catalogue import RateLimit
from app.services.errors import RateLimited
from app.services.rate_limiter import (
    IMAGE_TOKENS,
    UNSTATED_OUTPUT_TOKENS,
    Bucket,
    Estimate,
    RateLimiter,
    estimate,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def test_a_bucket_refills_over_a_minute_and_never_above_its_limit(clock: Clock) -> None:
    bucket = Bucket(60, clock)
    bucket.change(-60)
    assert bucket.remaining == 0
    assert bucket.wait(1) == pytest.approx(1.0)
    clock.now += 30
    assert bucket.remaining == 30
    assert bucket.wait(30) == 0
    clock.now += 3600
    assert bucket.remaining == 60
    bucket.change(100)
    assert bucket.remaining == 60


def test_requests_are_limited_for_each_label(clock: Clock) -> None:
    limiter = RateLimiter({"a": RateLimit(requests_per_minute=2)}, clock)
    limiter.count_request("a")
    limiter.count_request("a")
    with pytest.raises(RateLimited) as refused:
        limiter.count_request("a")
    assert refused.value.status_code == 429
    assert refused.value.headers == {
        "Retry-After": "30",
        "X-RateLimit-Limit-Requests": "2",
        "X-RateLimit-Remaining-Requests": "0",
    }
    for label in ("b", None):
        limiter.count_request(label)
    clock.now += 30
    limiter.count_request("a")


def test_tokens_are_held_and_then_settled(clock: Clock) -> None:
    limiter = RateLimiter({"a": RateLimit(tokens_per_minute=1000)}, clock)
    first = limiter.reserve("a", Estimate(100, 500))
    assert first and first.bucket.remaining == 400
    with pytest.raises(RateLimited) as refused:
        limiter.reserve("a", Estimate(100, 500))
    assert refused.value.headers and refused.value.headers["X-RateLimit-Remaining-Tokens"] == "400"
    assert refused.value.headers["Retry-After"] == "12"  # 200 tokens at 1000 a minute
    first.settle(150)
    assert first.bucket.remaining == 850
    assert limiter.reserve("a", Estimate(100, 500))


def test_using_more_than_was_held_has_to_be_waited_out(clock: Clock) -> None:
    limiter = RateLimiter({"a": RateLimit(tokens_per_minute=600)}, clock)
    held = limiter.reserve("a", Estimate(10))
    assert held
    held.settle(1200)
    assert held.bucket.remaining == 0
    with pytest.raises(RateLimited) as refused:
        limiter.reserve("a", Estimate(1))
    assert refused.value.headers and refused.value.headers["Retry-After"] == "61"
    clock.now += 61
    assert limiter.reserve("a", Estimate(1))


def test_a_request_larger_than_the_allowance_waits_for_all_of_it(clock: Clock) -> None:
    limiter = RateLimiter({"a": RateLimit(tokens_per_minute=100)}, clock)
    huge = Estimate(10, 10**18)
    held = limiter.reserve("a", huge)
    assert held and held.held == 100
    held.settle(0)  # the server refused it
    assert held.bucket.remaining == 100
    held = limiter.reserve("a", huge)
    with pytest.raises(RateLimited):
        limiter.reserve("a", huge)


def test_only_listed_figures_are_limited(clock: Clock) -> None:
    limiter = RateLimiter({"a": RateLimit(requests_per_minute=1)}, clock)
    assert limiter.limits_tokens("a") is False
    assert limiter.reserve("a", Estimate(10**9)) is None
    assert RateLimiter().reserve(None, Estimate(1)) is None
    RateLimiter().count_request("a")


@pytest.mark.parametrize(
    ("body", "generates", "expected"),
    [
        # 4 characters of role and 8 of content, at 4 a token.
        ({"messages": [{"role": "user", "content": "12345678"}]}, False, Estimate(3)),
        ({"prompt": "12345", "max_tokens": 7}, True, Estimate(2, 7)),
        ({"prompt": "1234"}, True, Estimate(1, UNSTATED_OUTPUT_TOKENS)),
        ({"prompt": "1234", "max_tokens": 7, "max_completion_tokens": 9}, True, Estimate(1, 9)),
        ({"prompt": "1234", "max_tokens": 7, "n": 3}, True, Estimate(1, 21)),
        ({"prompt": ["1234", "5678"], "max_tokens": 7}, True, Estimate(2, 14)),
        ({"prompt": [1, 2, 3], "max_tokens": 7}, True, Estimate(3, 7)),
        ({"prompt": [[1, 2], [3]], "max_tokens": 7}, True, Estimate(3, 14)),
        ({"input": ["1234", "data:image/png;base64," + "A" * 999]}, False, Estimate(1025)),
        # What is not text does not count, and nonsense is left for the server to refuse.
        ({"model": "x" * 99, "prompt": True, "max_tokens": "9"}, False, Estimate(0)),
        ({"prompt": "1234", "max_tokens": -5, "n": True}, True, Estimate(1, 1024)),
    ],
)
def test_the_estimate_of_a_request(
    body: dict[str, Any], generates: bool, expected: Estimate
) -> None:
    assert estimate(body, generates=generates) == expected


def test_an_image_counts_the_same_wherever_it_is() -> None:
    part = {"type": "image_url", "image_url": {"url": "http://images.test/" + "a" * 4000}}
    body = {"messages": [{"content": [part]}]}
    assert estimate(body, generates=False) == Estimate(IMAGE_TOKENS)


def test_deep_nesting_is_read() -> None:
    nested: Any = "1234"
    for _ in range(100_000):
        nested = [nested]
    assert estimate({"state": nested}, generates=False) == Estimate(1)
