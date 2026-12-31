"""One image in, Markdown or text out. Takes a file upload or JSON."""

from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from app.api import forward
from app.api.deps import (
    get_lifecycle,
    get_parse_guard,
    get_proxy,
    get_registry,
    get_settings,
)
from app.core.catalogue import Gateway
from app.schemas.parse import Page, ParseOptions, ParseRequest, ParseResponse, UsageInfo
from app.services.adapters import parse
from app.services.errors import BadRequest
from app.services.lifecycle import Lifecycle
from app.services.parse_guards import ParseGuard
from app.services.registry import Registry, Resolved
from app.services.reverse_proxy import Proxy

router = APIRouter()


async def _limited(request: Request, max_bytes: int) -> Request:
    """The request with its body read, refused as soon as it is too large."""
    too_large = BadRequest("The request is too large.", status_code=413)
    declared = request.headers.get("content-length", "")
    if declared.isdecimal() and int(declared) > max_bytes:
        raise too_large
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_bytes:
            raise too_large
        chunks.append(chunk)
    body = b"".join(chunks)

    async def replay() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(request.scope, replay)


async def _from_form(request: Request) -> tuple[ParseOptions, bytes, str | None]:
    async with request.form() as form:
        fields = {key: value for key, value in form.items() if isinstance(value, str)}
        options = ParseOptions.model_validate(fields)
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise BadRequest("Send the image as the form field 'file'.", param="file")
        return options, await upload.read(), upload.filename


async def _from_json(request: Request) -> tuple[ParseOptions, bytes, str | None]:
    payload = ParseRequest.model_validate_json(await request.body())
    if payload.image_base64 is not None:
        return payload, parse.decode_base64(payload.image_base64, "image_base64"), None
    if payload.url is not None:
        return payload, parse.from_url(payload.url, "url"), None
    assert payload.document is not None  # the model requires one of the three
    return payload, parse.from_url(payload.document.url, "document"), None


@router.post("/parse", response_model=ParseResponse)
@router.post("/ocr", response_model=ParseResponse)
async def parse_image(
    request: Request,
    registry: Registry = Depends(get_registry),
    proxy: Proxy = Depends(get_proxy),
    settings: Gateway = Depends(get_settings),
    lifecycle: Lifecycle = Depends(get_lifecycle),
    guard: ParseGuard = Depends(get_parse_guard),
) -> ParseResponse:
    # Before the upload is read: only so many are held at once.
    request.state.releases.append(guard.admit())
    max_image = int(settings.max_upload_mb * 1024 * 1024)
    # Base64 in JSON is a third longer than the image.
    body = await _limited(request, max_image * 4 // 3 + 65536)
    multipart = request.headers.get("content-type", "").startswith("multipart/form-data")
    try:
        options, image, filename = await (_from_form if multipart else _from_json)(body)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc
    # Before a model is started for it.
    guard.check_image(image, max_image)

    async def attempt(resolved: Resolved) -> ParseResponse:
        model = resolved.model.model
        record = forward.record_of(request)
        record.set({"parse.file.type": parse.media_type(image), "parse.file.size": len(image)})
        if filename:
            record.set({"parse.file.name": filename[:256]})
        # After any start, so that idle models may have been stopped to make room.
        async with guard.slot():
            # Built here: a waiting request holds no encoded copy of its image.
            upstream = parse.request_body(
                model, image, options.output_format, resolved.default_params
            )
            data, _ = await proxy.json(f"{resolved.model.url}/chat/completions", upstream)
        record.usage(data.get("usage"))
        text, finish_reason = parse.page(data)
        record.content("output", text)
        pages = [Page(index=0, markdown=text, finish_reason=finish_reason)]
        record.set({"parse.pages": len(pages)})
        return ParseResponse(
            model=model, pages=pages, usage_info=UsageInfo(pages_processed=len(pages))
        )

    def sent(defaults: Mapping[str, Any]) -> dict[str, Any]:
        return parse.request_body("", image, options.output_format, dict(defaults))

    return await forward.serve(
        request, registry, lifecycle, options.model, ("parse",), attempt, sent=sent
    )
