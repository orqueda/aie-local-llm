from pydantic import BaseModel


class ChatMessageIn(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI /v1/chat/completions request shape."""

    model: str
    messages: list[ChatMessageIn]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


class ChatCompletionChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionChoiceMessage
    finish_reason: str


class UsageOut(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageOut | None = None


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "aie-local-llm"


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


class RunningModel(BaseModel):
    name: str
    model: str
    url: str


class HealthResponse(BaseModel):
    """The running models by role; ``/health/{role}`` fills in that one only."""

    status: str
    chat: list[RunningModel] | None = None
    embed: list[RunningModel] | None = None
    rerank: list[RunningModel] | None = None
    parse: list[RunningModel] | None = None
