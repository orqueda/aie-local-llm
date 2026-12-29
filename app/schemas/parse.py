from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

OutputFormat = Literal["markdown", "text"]


class UrlValue(BaseModel):
    url: str


class Document(BaseModel):
    type: Literal["image_url", "document_url"]
    image_url: str | UrlValue | None = None
    document_url: str | UrlValue | None = None

    @property
    def url(self) -> str:
        value = self.image_url if self.type == "image_url" else self.document_url
        if value is None:
            raise ValueError(f"document of type {self.type} needs {self.type}")
        return value.url if isinstance(value, UrlValue) else value

    @model_validator(mode="after")
    def _complete(self) -> "Document":
        _ = self.url
        return self


class ParseOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1)
    output_format: OutputFormat = "markdown"


class ParseRequest(ParseOptions):
    """The JSON form: exactly one of ``image_base64``, ``url`` or ``document``."""

    image_base64: str | None = None
    url: str | None = None
    document: Document | None = None

    @model_validator(mode="after")
    def _one_source(self) -> "ParseRequest":
        given = [v for v in (self.image_base64, self.url, self.document) if v is not None]
        if len(given) != 1:
            raise ValueError("give exactly one of image_base64, url or document")
        return self


class Page(BaseModel):
    index: int
    markdown: str
    finish_reason: str | None = None


class UsageInfo(BaseModel):
    pages_processed: int


class ParseResponse(BaseModel):
    object: Literal["ocr"] = "ocr"
    model: str
    pages: list[Page]
    usage_info: UsageInfo
