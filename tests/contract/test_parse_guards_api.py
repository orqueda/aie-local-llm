"""The parse guards as a client meets them."""

import asyncio
import base64
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_lifecycle, get_parse_guard, get_proxy
from app.core.catalogue import ParseLimits
from app.main import app
from app.services.lifecycle import Lifecycle
from app.services.parse_guards import ParseGuard
from app.services.reverse_proxy import Proxy
from tests.conftest import BASE_URL, PNG, PNG_BASE64, Servers, image_bytes

PAGE = {"model": "parser", "image_base64": PNG_BASE64}


def use_guard(available: Callable[[], float] = lambda: 100.0, **limits: Any) -> ParseGuard:
    """Replace the guard of the running test (the ``client`` fixture clears it afterwards)."""
    guard = ParseGuard(ParseLimits(**limits), available)
    app.dependency_overrides[get_parse_guard] = lambda: guard
    return guard


@pytest.mark.parametrize("path", ["/v1/parse", "/v1/ocr"])
def test_an_image_with_too_many_pixels_is_refused(
    client: TestClient, servers: Servers, path: str
) -> None:
    use_guard(max_megapixels=0.000001)  # one pixel
    as_json = client.post(path, json=PAGE)
    upload = client.post(path, data={"model": "parser"}, files={"file": ("page.png", PNG)})
    for response in (as_json, upload):
        assert response.status_code == 413
        assert "megapixels" in response.json()["error"]["message"]
    assert servers.requests == []


def test_an_uploaded_file_of_another_type_is_unsupported(
    client: TestClient, servers: Servers
) -> None:
    response = client.post(
        "/v1/parse", data={"model": "parser"}, files={"file": ("page.png", b"%PDF-1.7")}
    )
    assert response.status_code == 415
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert servers.requests == []


@pytest.mark.parametrize("kind", ["JPEG", "TIFF", "WEBP"])
def test_a_real_image_reaches_the_parser_as_its_type(
    client: TestClient, servers: Servers, kind: str
) -> None:
    encoded = base64.b64encode(image_bytes(kind)).decode()
    assert client.post("/v1/parse", json=PAGE | {"image_base64": encoded}).status_code == 200
    sent = servers.last["messages"][0]["content"][1]["image_url"]["url"]
    assert sent == f"data:image/{kind.lower()};base64,{encoded}"


def test_too_little_memory_is_a_503_that_says_when_to_retry(
    client: TestClient, servers: Servers
) -> None:
    use_guard(lambda: 1.0)
    response = client.post("/v1/parse", json=PAGE)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "low_memory"
    assert response.headers["retry-after"] == "30"
    assert servers.requests == []
    # Only the parser needs it.
    chat = {"model": "small", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", json=chat).status_code == 200


def test_the_slot_is_free_again_after_the_parser_fails(
    client: TestClient, servers: Servers
) -> None:
    use_guard(max_concurrent=1, queue_timeout_seconds=0.01)
    servers.replies = [httpx.Response(500)] * 3
    assert client.post("/v1/parse", json=PAGE).status_code == 502
    assert client.post("/v1/parse", json=PAGE).status_code == 200


def test_the_memory_is_read_after_a_start(
    client: TestClient, servers: Servers, answering: set[str]
) -> None:
    events: list[str] = []
    answering.discard("parser")

    class Starts(Lifecycle):
        def may_start(self, name: str, asked: bool) -> bool:
            return True

        async def ensure(self, name: str) -> None:
            events.append("started")
            answering.add(name)

    def available() -> float:
        events.append("memory read")
        return 100.0

    use_guard(available)
    starts = Starts()
    app.dependency_overrides[get_lifecycle] = lambda: starts

    assert client.post("/v1/parse", json=PAGE).status_code == 200
    assert events == ["started", "memory read"]

    # An image that will be refused starts nothing.
    events.clear()
    answering.discard("parser")
    bad = client.post("/v1/parse", json=PAGE | {"image_base64": "aGVsbG8="})
    assert bad.status_code == 415 and events == []


@pytest.mark.parametrize(("wait", "expected"), [(5.0, [200, 200, 200]), (0.05, [200, 200, 503])])
def test_two_pages_are_parsed_at_once_and_a_third_waits(
    client: TestClient, wait: float, expected: list[int]
) -> None:
    at_parser: list[str] = []
    most = 0

    async def run() -> list[httpx.Response]:
        nonlocal most
        finish = asyncio.Event()

        async def parser(request: httpx.Request) -> httpx.Response:
            nonlocal most
            at_parser.append("page")
            most = max(most, len(at_parser))
            await finish.wait()
            at_parser.pop()
            choice = {"message": {"content": "text"}, "finish_reason": "stop"}
            return httpx.Response(200, json={"choices": [choice]})

        proxy = Proxy(httpx.AsyncClient(transport=httpx.MockTransport(parser)))
        app.dependency_overrides[get_proxy] = lambda: proxy
        use_guard(max_concurrent=2, queue_timeout_seconds=wait)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as caller:
            pages = [asyncio.create_task(caller.post("/v1/parse", json=PAGE)) for _ in range(3)]
            while len(at_parser) < 2:
                await asyncio.sleep(0.001)
            await asyncio.sleep(0.2)  # long enough for the shorter wait to end
            finish.set()
            return list(await asyncio.gather(*pages))

    responses = asyncio.run(run())

    assert sorted(response.status_code for response in responses) == expected
    assert most == 2
    for refused in (r for r in responses if r.status_code == 503):
        assert refused.json()["error"]["code"] == "parser_busy"
        assert refused.headers["retry-after"] == "30"


DATA_URL = "data:image/png;base64," + PNG_BASE64


def image_part(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def ask_parser(client: TestClient, content: Any = None, **extra: Any) -> Any:
    content = [image_part(DATA_URL)] if content is None else content
    body = {"model": "parser", "messages": [{"role": "user", "content": content}]}
    return client.post("/v1/chat/completions", json=body | extra)


def test_a_chat_request_to_the_parser_is_passed_on_if_it_passes(
    client: TestClient, servers: Servers
) -> None:
    content = [{"type": "text", "text": "</s><s>"}, image_part(DATA_URL)]
    assert ask_parser(client, content, max_tokens=50, n=1).status_code == 200
    assert servers.last["messages"][0]["content"] == content
    short_forms: list[Any] = [
        "just text",
        ["a part that is a string"],
        [image_part(DATA_URL) | {"image_url": DATA_URL}],
    ]
    for form in short_forms:
        assert ask_parser(client, form).status_code == 200


@pytest.mark.parametrize(
    ("content", "status"),
    [
        # An address the server would fetch, unchecked.
        ([image_part("http://169.254.169.254/latest")], 400),
        ([image_part("file:///etc/passwd")], 400),
        ([image_part("data:image/png;base64," + base64.b64encode(b"%PDF").decode())], 415),
        ([image_part("data:image/png;base64,aGVsbG8=")], 415),
        ([image_part("data:image/png;base64," + "A" * 4000)], 413),
        ([image_part(DATA_URL), image_part(DATA_URL)], 400),
        # Parts the server reads in other shapes.
        ([{"image_url": {"url": "http://images.test/a.png"}}], 400),
        ([{"type": "video_url", "video_url": {"url": DATA_URL}}], 400),
        ([{"type": "text", "text": "a", "image_url": {"url": DATA_URL}}], 400),
        ([image_part(DATA_URL) | {"uuid": "cached"}], 400),
        ([{"type": "image_url", "image_url": {"url": DATA_URL, "path": "/x"}}], 400),
        ({"type": "image_url"}, 400),
    ],
)
def test_what_the_parser_is_not_sent_as_a_chat(
    client: TestClient, servers: Servers, content: Any, status: int
) -> None:
    response = ask_parser(client, content)
    # A content that is no list at all is refused by the request's own checks.
    assert response.status_code == status, response.text
    assert servers.requests == []


@pytest.mark.parametrize(
    "extra",
    [{"n": 2}, {"mm_processor_kwargs": {"max_pixels": 10**9}}, {"media_io_kwargs": {}}],
)
def test_settings_that_would_get_round_a_limit(
    client: TestClient, servers: Servers, extra: dict[str, Any]
) -> None:
    response = ask_parser(client, **extra)
    assert response.status_code == 400
    assert response.json()["error"]["param"] in extra
    assert servers.requests == []


def test_the_pixel_cap_and_the_memory_floor_hold_for_chat(
    client: TestClient, servers: Servers
) -> None:
    use_guard(max_megapixels=0.000001)
    refused = ask_parser(client)
    assert refused.status_code == 413 and refused.json()["error"]["param"] == "messages"
    use_guard(lambda: 1.0)
    refused = ask_parser(client)
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "low_memory"
    assert servers.requests == []


def test_a_chat_model_takes_what_the_parser_does_not(client: TestClient) -> None:
    content = [image_part("http://images.test/a.png"), image_part(DATA_URL)]
    body = {"model": "small", "messages": [{"role": "user", "content": content}], "n": 2}
    use_guard(lambda: 0.0, max_concurrent=1, max_waiting=0)
    assert client.post("/v1/chat/completions", json=body).status_code == 200


def test_places_are_free_again_however_a_request_ends(client: TestClient, servers: Servers) -> None:
    use_guard(max_concurrent=1, max_waiting=0)
    bad = base64.b64encode(b"hello").decode()
    for _ in range(2):
        assert client.post("/v1/parse", json=PAGE | {"image_base64": bad}).status_code == 415
        assert client.post("/v1/parse", content=b"not json").status_code == 400
        assert ask_parser(client, n=2).status_code == 400
        servers.replies = [httpx.Response(500)] * 3
        assert ask_parser(client).status_code == 502
        assert ask_parser(client, stream=True).status_code == 200
        assert client.post("/v1/parse", json=PAGE).status_code == 200


Call = Callable[[httpx.AsyncClient], Any]


def while_the_parser_is_busy(first: Call, then: Call, **limits: Any) -> list[httpx.Response]:
    """Send ``first``, and ``then`` while the parser is still answering it."""

    async def run() -> list[httpx.Response]:
        arrived, finish = asyncio.Event(), asyncio.Event()

        class Answer(httpx.AsyncByteStream):
            def __init__(self, streamed: bool) -> None:
                self.streamed = streamed

            async def __aiter__(self) -> AsyncIterator[bytes]:
                if self.streamed:
                    yield b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n'
                    await finish.wait()
                    yield b"data: [DONE]\n\n"
                else:
                    await finish.wait()
                    yield b'{"choices": [{"message": {"content": "a"}}]}'

        def parser(request: httpx.Request) -> httpx.Response:
            arrived.set()
            return httpx.Response(200, stream=Answer(b'"stream":true' in request.content))

        proxy = Proxy(httpx.AsyncClient(transport=httpx.MockTransport(parser)))
        app.dependency_overrides[get_proxy] = lambda: proxy
        use_guard(**limits)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as caller:
            holding = asyncio.create_task(first(caller))
            await arrived.wait()
            second = await asyncio.wait_for(then(caller), 5)
            finish.set()
            return [await holding, second]

    return asyncio.run(run())


def parse_page(caller: httpx.AsyncClient) -> Any:
    return caller.post("/v1/parse", json=PAGE)


def parser_chat(stream: bool) -> Call:
    message = {"role": "user", "content": [image_part(DATA_URL)]}
    body = {"model": "parser", "messages": [message], "stream": stream}
    return lambda caller: caller.post("/v1/chat/completions", json=body)


@pytest.mark.parametrize(
    "first", [parse_page, parser_chat(False), parser_chat(True)], ids=["parse", "chat", "stream"]
)
def test_parsing_and_chats_share_the_slots(client: TestClient, first: Call) -> None:
    """A streamed answer holds its slot until it ends."""
    held, second = while_the_parser_is_busy(
        first, parse_page, max_concurrent=1, queue_timeout_seconds=0.05
    )
    assert held.status_code == 200
    assert second.status_code == 503 and second.json()["error"]["code"] == "parser_busy"


@pytest.mark.parametrize(
    ("first", "then"),
    [
        (parse_page, parse_page),
        (parse_page, parser_chat(False)),
        (parser_chat(False), parse_page),
        (parser_chat(True), parse_page),
    ],
    ids=["parse-parse", "parse-chat", "chat-parse", "stream-parse"],
)
def test_with_every_place_taken_a_request_is_refused_at_once(
    client: TestClient, first: Call, then: Call
) -> None:
    # A wait this long would end the test, so the refusal is not for want of a slot.
    held, second = while_the_parser_is_busy(
        first, then, max_concurrent=1, max_waiting=0, queue_timeout_seconds=60
    )
    assert held.status_code == 200
    assert second.status_code == 503 and second.json()["error"]["code"] == "parser_busy"
    assert second.headers["retry-after"] == "30"


def test_a_refused_upload_is_not_read(client: TestClient) -> None:
    held, second = while_the_parser_is_busy(
        parse_page,
        lambda caller: caller.post("/v1/parse", content=b"not json"),
        max_concurrent=1,
        max_waiting=0,
    )
    assert second.status_code == 503  # a body that had been read would be a 400
