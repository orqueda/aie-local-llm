import asyncio

import httpx

from app.services.adapters import rerank
from app.services.adapters.parse import clean
from app.services.errors import UpstreamRejected
from app.services.registry import Model
from app.services.reverse_proxy import Proxy, relay
from tests.conftest import Stream, sse

CHOICE = {"choices": [{"delta": {"content": "a"}}], "usage": None}
USAGE_ONLY = {"choices": [], "usage": {"total_tokens": 1}}


async def _read(stream: Stream, *, drop_usage: bool) -> bytes:
    response = httpx.Response(200, stream=stream)
    return b"".join([c async for c in relay(response, drop_usage=drop_usage)])


def test_the_usage_chunk_is_removed_however_the_bytes_arrive() -> None:
    for separator in ("\n\n", "\r\n\r\n"):
        body = sse(CHOICE, USAGE_ONLY, separator=separator)
        for size in (1, 5, len(body)):
            out = asyncio.run(_read(Stream(body, size), drop_usage=True))
            assert out == sse(CHOICE, separator=separator)


def test_a_client_that_stops_reading_closes_the_request() -> None:
    stream = Stream(sse(CHOICE, CHOICE), size=4)

    async def read_one_piece() -> None:
        chunks = relay(httpx.Response(200, stream=stream), drop_usage=False)
        await anext(chunks)
        await chunks.aclose()  # type: ignore[attr-defined]

    asyncio.run(read_one_piece())
    assert stream.closed


def test_at_most_32_pairs_are_in_flight() -> None:
    state = {"now": 0, "most": 0}

    async def handle(request: httpx.Request) -> httpx.Response:
        state["now"] += 1
        state["most"] = max(state["most"], state["now"])
        await asyncio.sleep(0.001)
        state["now"] -= 1
        return httpx.Response(200, json={"data": [{"probs": [0]}]})

    model = Model("r", "rerank", "org/r", "http://r.test/v1", "http://r.test/health")

    async def run() -> int:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            ranked, _ = await rerank.score(Proxy(client), model, "q", ["d"] * 100)
        return len(ranked)

    assert asyncio.run(run()) == 100 and state["most"] == 32


def test_parser_tokens_are_removed_and_tables_kept() -> None:
    raw = (
        "<s><x_0.05><y_0.1>\\begin{tabular}{ll} a & b \\end{tabular}<x_1><y_1>"
        "<class_Table>\n\n\n\n<pad>"
    )
    assert clean(raw) == "\\begin{tabular}{ll} a & b \\end{tabular}"


def test_field_errors_reach_the_caller_without_the_values_sent() -> None:
    detail = [
        {"loc": ["body", "questions", "q"], "msg": "unknown type", "input": "private text"},
        {"loc": ["body"], "msg": "state is required"},
    ]

    async def ask() -> UpstreamRejected:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(422, json={"detail": detail})
        )
        async with httpx.AsyncClient(transport=transport) as client:
            try:
                await Proxy(client).send("http://s.test/v1/systemone", {})
            except UpstreamRejected as exc:
                return exc
        raise AssertionError("not rejected")

    error = asyncio.run(ask())
    assert error.status_code == 422
    assert error.message == "questions.q: unknown type; state is required"
