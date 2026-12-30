"""Model lists, stopping and health."""

from pydantic import BaseModel, ConfigDict


class ModelObject(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "aie-local-llm"
    role: str
    status: str


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[ModelObject]


class ModelDetail(BaseModel):
    entry: str
    model: str
    role: str
    runtime: str | None
    status: str
    memory: dict[str, float] | None


class ModelInfoRow(BaseModel):
    model_name: str
    model_info: ModelDetail


class ModelInfoResponse(BaseModel):
    data: list[ModelInfoRow]


class StopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    """An alias, an entry's name or a model id."""


class StopResponse(BaseModel):
    model: str
    """As it was asked for."""
    stopped: list[str]
    """The entries whose container was stopped; empty if none was running."""


class RunningModel(BaseModel):
    name: str
    model: str
    url: str


class HealthResponse(BaseModel):
    """The running models by role; ``/health/{role}`` fills in that one only."""

    status: str
    chat: list[RunningModel] | None = None
    decision: list[RunningModel] | None = None
    embed: list[RunningModel] | None = None
    rerank: list[RunningModel] | None = None
    parse: list[RunningModel] | None = None


class ProbeResponse(BaseModel):
    status: str
