"""Turning an image into the parser's request, and its answer into Markdown or text."""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any

from app.services.adapters import formats
from app.services.errors import BadRequest, UpstreamFailed

_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)
# Box corners, block classes and sequence markers in the parser's output.
_TOKENS = re.compile(r"<(?:x|y)_[\d.]+>|<class_[^<>]*>|</?s>|<pad>|<tbc>")
_BLANK_LINES = re.compile(r"\n{3,}")


def _media_type(image: bytes) -> str:
    if image.startswith(b"%PDF"):
        raise BadRequest("PDF files are not supported; send one page as an image.", param="file")
    if image[:4] == b"RIFF" and image[8:12] == b"WEBP":
        return "image/webp"
    for magic, media_type in _MAGIC:
        if image.startswith(magic):
            return media_type
    raise BadRequest("The file is not an image in a supported format.", param="file")


def decode_base64(text: str, param: str) -> bytes:
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadRequest("The image is not valid base64.", param=param) from exc


def from_url(url: str, param: str) -> bytes:
    """The bytes of a base64 ``data:`` URL. Nothing is fetched from the network."""
    header, comma, payload = url.partition(",")
    if not (header.startswith("data:") and header.endswith(";base64") and comma):
        raise BadRequest(
            "Only base64 data: URLs are accepted; the gateway does not fetch from the network.",
            param=param,
        )
    return decode_base64(payload, param)


def request_body(
    model: str, image: bytes, output_format: str, defaults: dict[str, Any], max_bytes: int
) -> dict[str, Any]:
    if len(image) > max_bytes:
        raise BadRequest("The image is too large.", status_code=413, param="file")
    data_url = f"data:{_media_type(image)};base64,{base64.b64encode(image).decode()}"
    prompt = formats.PARSE_TEXT_PROMPT if output_format == "text" else formats.PARSE_PROMPT
    body = formats.parse_payload(model, data_url, prompt=prompt)
    # The entry's defaults win over the built-in sampling settings, not over the request itself.
    return {**body, **defaults, "model": body["model"], "messages": body["messages"]}


def clean(raw: str) -> str:
    """The parser's blocks without box and class tokens. Tables stay as the model wrote them."""
    return _BLANK_LINES.sub("\n\n", _TOKENS.sub("", raw)).strip()


def page(response: dict[str, Any]) -> tuple[str, str | None]:
    """The page's text and why generation ended (``length`` means it was cut off)."""
    try:
        choice = response["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise UpstreamFailed() from exc
    if not isinstance(content, str):
        raise UpstreamFailed()
    return clean(content), choice.get("finish_reason")
