"""The parse guards by themselves: what an image must be, slots and the memory floor."""

import asyncio
import struct
import zlib

import pytest

from app.core.catalogue import ParseLimits
from app.services.errors import BadRequest, GatewayError, LowMemory, ParserBusy, UnsupportedImage
from app.services.parse_guards import ParseGuard, _available_gib
from tests.conftest import PNG, image_bytes

MB = 1024 * 1024


def png_claiming(width: int, height: int) -> bytes:
    """A few dozen bytes whose header declares an image of this size."""

    def chunk(name: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    body = chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00")) + chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + body


def gif_with_a_frame(width: int, height: int) -> bytes:
    """A GIF whose screen is one pixel and whose first frame is not."""
    screen = b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + b"\x00\x00\x00\xff\xff\xff"
    frame = b"," + struct.pack("<HHHHB", 0, 0, width, height, 0)
    return screen + frame + b"\x02\x02\x44\x01\x00;"


def refusal(guard: ParseGuard, image: bytes, max_bytes: int = MB) -> GatewayError:
    with pytest.raises(GatewayError) as refused:
        guard.check_image(image, max_bytes)
    return refused.value


@pytest.mark.parametrize("kind", ["PNG", "JPEG", "GIF", "BMP", "TIFF", "WEBP"])
def test_each_supported_type_is_read(kind: str) -> None:
    ParseGuard().check_image(image_bytes(kind), MB)
    # 30 x 40 is 1,200 pixels: the size is read, whatever the type.
    small = ParseGuard(ParseLimits(max_megapixels=0.0011))
    assert refusal(small, image_bytes(kind, (30, 40))).status_code == 413
    ParseGuard(ParseLimits(max_megapixels=0.0012)).check_image(image_bytes(kind, (30, 40)), MB)


@pytest.mark.parametrize("image", [b"%PDF-1.7", b"hello", b"\x00\x00\x01\x00icon", b""])
def test_other_types_are_unsupported(image: bytes) -> None:
    error = refusal(ParseGuard(), image)
    assert isinstance(error, UnsupportedImage) and error.status_code == 415


@pytest.mark.parametrize(
    "image", [b"\x89PNG\r\n\x1a\n0000", b"\xff\xd8\xff", b"GIF89a", b"BM", b"II*\x00", PNG[:20]]
)
def test_a_known_type_that_cannot_be_read_is_a_bad_request(image: bytes) -> None:
    error = refusal(ParseGuard(), image)
    assert type(error) is BadRequest and error.status_code == 400


def test_the_size_is_checked_first() -> None:
    error = refusal(ParseGuard(), b"%PDF" + bytes(100), max_bytes=50)
    assert error.status_code == 413


# 100 million pixels are over the limit here; a billion are over the decoder's own.
@pytest.mark.parametrize("side", [10_000, 32_000])
def test_a_small_file_that_decodes_to_a_huge_image_is_refused(side: int) -> None:
    image = png_claiming(side, side)
    assert len(image) < 100
    assert refusal(ParseGuard(), image).status_code == 413


def test_a_gif_frame_larger_than_its_screen_counts() -> None:
    """The reason the decoder's own reading of the size is used."""
    assert refusal(ParseGuard(), gif_with_a_frame(30_000, 30_000)).status_code == 413
    assert refusal(ParseGuard(), gif_with_a_frame(10_000, 10_000)).status_code == 413


def test_no_more_than_the_slots_are_in_use_at_once() -> None:
    async def run() -> int:
        guard = ParseGuard(ParseLimits(max_concurrent=2), lambda: 100.0)
        held, most = 0, 0

        async def page() -> None:
            nonlocal held, most
            async with guard.slot():
                held += 1
                most = max(most, held)
                await asyncio.sleep(0.001)
                held -= 1

        await asyncio.gather(*(page() for _ in range(7)))
        return most

    assert asyncio.run(run()) == 2


def test_a_wait_that_is_too_long_is_refused_and_takes_no_slot() -> None:
    async def run() -> None:
        limits = ParseLimits(max_concurrent=1, queue_timeout_seconds=0.01)
        guard = ParseGuard(limits, lambda: 100.0)
        async with guard.slot():
            with pytest.raises(ParserBusy) as refused:
                async with guard.slot():
                    pass
            assert refused.value.status_code == 503
            assert refused.value.headers == {"Retry-After": "30"}
        async with guard.slot():
            pass

    asyncio.run(run())


def test_the_slot_is_given_back_after_a_failure_or_a_cancellation() -> None:
    async def run() -> None:
        guard = ParseGuard(ParseLimits(max_concurrent=1, queue_timeout_seconds=1), lambda: 100.0)
        with pytest.raises(RuntimeError):
            async with guard.slot():
                raise RuntimeError("the server broke")

        async def forever() -> None:
            async with guard.slot():
                await asyncio.Event().wait()

        working, waiting = asyncio.create_task(forever()), asyncio.create_task(forever())
        await asyncio.sleep(0)
        for task in (waiting, working):
            task.cancel()
        await asyncio.gather(working, waiting, return_exceptions=True)
        async with guard.slot():
            pass

    asyncio.run(run())


def test_too_little_memory_refuses_and_frees_the_slot() -> None:
    async def run() -> None:
        available: list[float | None] = [3.99]
        guard = ParseGuard(ParseLimits(max_concurrent=1), lambda: available[0])
        with pytest.raises(LowMemory) as refused:
            async with guard.slot():
                pytest.fail("the page was let through")
        assert refused.value.status_code == 503
        assert "3.9 GiB" in refused.value.message and "4 GiB" in refused.value.message
        assert refused.value.headers == {"Retry-After": "30"}
        for enough in (4.0, None):  # None: a host where it cannot be read
            available[0] = enough
            async with guard.slot():
                pass

    asyncio.run(run())


def test_the_hosts_memory_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.parse_guards.read_host_memory", lambda: (12.5, 100.0))
    assert _available_gib() == 12.5

    def unreadable() -> tuple[float, float]:
        raise FileNotFoundError

    monkeypatch.setattr("app.services.parse_guards.read_host_memory", unreadable)
    assert _available_gib() is None


def test_only_so_many_requests_are_held_at_once() -> None:
    guard = ParseGuard(ParseLimits(max_concurrent=2, max_waiting=1))
    places = [guard.admit() for _ in range(3)]
    with pytest.raises(ParserBusy):
        guard.admit()
    places[0]()
    places[0]()  # giving it back twice frees only one
    guard.admit()
    with pytest.raises(ParserBusy):
        guard.admit()


def test_a_slot_given_back_twice_is_one_slot() -> None:
    async def run() -> None:
        limits = ParseLimits(max_concurrent=1, queue_timeout_seconds=0.01)
        guard = ParseGuard(limits, lambda: 100.0)
        release = await guard.acquire()
        release()
        release()
        await guard.acquire()
        with pytest.raises(ParserBusy):
            await guard.acquire()

    asyncio.run(run())
