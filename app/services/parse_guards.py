"""What a request must pass before it reaches the parser, on the parse endpoint or as a chat.

Only so many requests are held at once, since each keeps its upload in memory. The image is checked
before anything is started for it: its size, its type by its first bytes, and its number of pixels,
since a small file can decode to a huge image. Then, once the model is there, the request waits for
one of a few slots, and is sent only while the host has memory to spare.
"""

from __future__ import annotations

import asyncio
import io
import math
import warnings
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

from PIL import Image

from app.aux_models.memory import read_host_memory
from app.core.catalogue import ParseLimits
from app.services.adapters.parse import from_url, media_type
from app.services.errors import BadRequest, GatewayError, LowMemory, ParserBusy
from app.services.lifecycle import RETRY_AFTER_S

# Pillow warns about large images as it opens them; the gateway applies its own limit.
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

# Pillow's names for the types ``media_type`` accepts: no other decoder is tried.
_FORMATS = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/gif": "GIF",
    "image/bmp": "BMP",
    "image/tiff": "TIFF",
    "image/webp": "WEBP",
}


def _pixels(image: bytes, kind: str) -> int:
    """From the image's header: the pixels themselves are not decoded here."""
    try:
        with Image.open(io.BytesIO(image), formats=[_FORMATS[kind]]) as opened:
            width, height = opened.size
    except Image.DecompressionBombError as exc:  # Pillow's own, far higher, limit
        raise BadRequest("The image has too many pixels.", status_code=413, param="file") from exc
    except Exception as exc:  # a decoder fails in many ways on bytes it was not meant for
        raise BadRequest("The image cannot be read.", param="file") from exc
    return width * height


# Chat settings that change how the server loads or resizes an image.
_IMAGE_SETTINGS = ("mm_processor_kwargs", "media_io_kwargs")


def _refused(message: str, param: str = "messages") -> BadRequest:
    return BadRequest(message, param=param)


def _image_url(part: Any) -> str | None:
    """The address of an image part, or ``None`` for a text part. Anything else is refused.

    A list of what is allowed: the server reads parts in more shapes than the gateway can check.
    """
    if isinstance(part, str):
        return None
    if isinstance(part, Mapping):
        if part.get("type") == "text" and set(part) <= {"type", "text"}:
            return None
        if part.get("type") == "image_url" and set(part) <= {"type", "image_url"}:
            value = part.get("image_url")
            if isinstance(value, Mapping) and set(value) <= {"url", "detail"}:
                value = value.get("url")
            if isinstance(value, str):
                return value
    raise _refused("The parser takes text parts and image_url parts only.")


def _images(messages: Any) -> list[str]:
    urls = []
    for message in messages:
        content = message.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise _refused("A message's content is text or a list of parts.")
        urls += [url for part in content if (url := _image_url(part)) is not None]
    return urls


def _once(release: Callable[[], None]) -> Callable[[], None]:
    done = False

    def call() -> None:
        nonlocal done
        if not done:
            done = True
            release()

    return call


def _busy() -> ParserBusy:
    return ParserBusy(
        "The parser is busy. Try again shortly.", headers={"Retry-After": str(RETRY_AFTER_S)}
    )


def _available_gib() -> float | None:
    """Host memory available now; ``None`` where it cannot be read."""
    try:
        return read_host_memory()[0]
    except (OSError, KeyError, ValueError):
        return None


class ParseGuard:
    """The limits of ``gateway.parse``. One for the gateway, so the slots are shared."""

    def __init__(
        self,
        limits: ParseLimits | None = None,
        available_gib: Callable[[], float | None] = _available_gib,
    ) -> None:
        self.limits = limits or ParseLimits()
        self._slots = asyncio.Semaphore(self.limits.max_concurrent)
        self._available_gib = available_gib
        self._held = 0

    def admit(self) -> Callable[[], None]:
        """Take a place for a request whose upload the gateway is to hold, or raise.

        There are as many places as there are slots and requests that may wait for one. The
        returned call gives the place back; calling it twice does no harm.
        """
        if self._held >= self.limits.max_concurrent + self.limits.max_waiting:
            raise _busy()
        self._held += 1

        def leave() -> None:
            self._held -= 1

        return _once(leave)

    def check_chat(self, body: Mapping[str, Any], max_bytes: int) -> None:
        """Hold a chat request to the parser to what the parse endpoint would take."""
        for setting in _IMAGE_SETTINGS:
            if body.get(setting) is not None:
                raise _refused(f"{setting} cannot be set for the parser.", setting)
        if body.get("n") not in (None, 1):
            raise _refused("The parser gives one answer to a request.", "n")
        urls = _images(body["messages"])
        if len(urls) > 1:
            raise _refused("Send the parser one image in a request.")
        for url in urls:
            try:
                # By its length first, so that nothing far too large is decoded.
                if len(url) > max_bytes * 4 // 3 + 128:
                    raise BadRequest("The image is too large.", status_code=413)
                self.check_image(from_url(url, "messages"), max_bytes)
            except GatewayError as exc:
                exc.param = "messages"
                raise

    def check_image(self, image: bytes, max_bytes: int) -> None:
        """Raise unless the image is small enough, of a known type, and readable."""
        if len(image) > max_bytes:
            raise BadRequest("The image is too large.", status_code=413, param="file")
        if _pixels(image, media_type(image)) > self.limits.max_megapixels * 1_000_000:
            raise BadRequest(
                f"The image has more than {self.limits.max_megapixels:g} megapixels.",
                status_code=413,
                param="file",
            )

    async def acquire(self) -> Callable[[], None]:
        """Wait for a slot, then see that there is memory for a page.

        The returned call gives the slot back; calling it twice does no harm.
        """
        try:
            async with asyncio.timeout(self.limits.queue_timeout_seconds):
                await self._slots.acquire()
        except TimeoutError:
            raise _busy() from None
        release = _once(self._slots.release)
        floor = self.limits.min_available_gib
        available = self._available_gib()
        if available is not None and available < floor:
            release()
            raise LowMemory(
                f"The host has {math.floor(available * 10) / 10:g} GiB of memory available "
                f"and parsing needs {floor:g} GiB. Try again shortly.",
                headers={"Retry-After": str(RETRY_AFTER_S)},
            )
        return release

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """Hold one of the slots while the parser works on a page."""
        release = await self.acquire()
        try:
            yield
        finally:
            release()
