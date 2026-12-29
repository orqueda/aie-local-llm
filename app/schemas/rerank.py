from pydantic import BaseModel, ConfigDict, Field


class TextDocument(BaseModel):
    text: str


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    query: str = Field(min_length=1)
    documents: list[str | TextDocument] = Field(min_length=1)
    top_n: int | None = Field(default=None, ge=1)
    return_documents: bool = False


class RerankResult(BaseModel):
    index: int
    relevance_score: float
    document: TextDocument | None = None


class RerankTokens(BaseModel):
    input_tokens: int


class RerankMeta(BaseModel):
    tokens: RerankTokens


class RerankResponse(BaseModel):
    id: str
    results: list[RerankResult]
    meta: RerankMeta
