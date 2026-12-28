"""``config/models.yaml``: every model that can be started or routed to.

The gateway and the launcher read the same entries. Reading them starts nothing.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import clear_config_cache, load_yaml

FlagValue = bool | int | float | str | list[int | str] | dict[str, Any] | None
Role = Literal["chat", "embed", "rerank", "parse"]
ROLES: tuple[Role, ...] = get_args(Role)

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# Merged over the template's mapping; every other setting replaces the template's.
_MERGED = ("flags", "text_only_flags", "env")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CacheFile(_Strict):
    """A file the server needs, downloaded once into ``cache_dir`` and checked."""

    path: str
    url: str = Field(pattern="^https://")
    sha256: str = Field(pattern="^[0-9a-f]{64}$")

    @field_validator("path")
    @classmethod
    def _inside_cache(cls, path: str) -> str:
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"path must stay inside the cache directory: {path}")
        return path


class MemoryNeed(_Strict):
    gpu_gib: float = Field(gt=0)
    host_gib: float = Field(ge=0)
    min_gpu_gib: float | None = Field(default=None, gt=0)


class Reserve(_Strict):
    reserve_gib: float = Field(ge=0)


class ModelEntry(_Strict):
    description: str
    role: Role
    kind: Literal["embeddings", "classify", "chat"]
    model: str
    extends: str | None = None
    runtime: Literal["vllm", "sglang", "llamacpp"] | None = None
    base_url: str | None = None
    """Set only for a server run elsewhere, which the launcher never starts."""
    revision: str | None = None
    port: int | None = Field(default=None, gt=0, lt=65536)
    image: str | None = None
    max_model_len: int | None = Field(default=None, gt=0)
    memory: MemoryNeed | None = None
    env_prefix: str | None = None
    entrypoint: str | None = None
    command: list[str] = Field(default_factory=list)
    """Arguments between the image and the model."""
    gguf: str | None = None
    flags: dict[str, FlagValue] = Field(default_factory=dict)
    text_only_flags: dict[str, FlagValue] | None = None
    env: dict[str, str] = Field(default_factory=dict)
    files: list[CacheFile] = Field(default_factory=list)
    skip_files: list[str] = Field(default_factory=list)
    """Repository paths not to download. The launcher then fetches the rest itself and starts the
    server offline, so the server cannot fetch them either."""
    chat_template: bool = False
    draft_tokens: int = Field(default=0, ge=0, le=32)
    max_num_seqs: int | None = Field(default=None, gt=0)

    @property
    def launchable(self) -> bool:
        return self.runtime is not None

    @property
    def served_model(self) -> str:
        """The name a client sends as ``model``."""
        if self.gguf:
            return f"{self.model}:{self.gguf.removesuffix('.gguf')}"
        return self.model

    @property
    def url(self) -> str:
        return self.base_url or f"http://127.0.0.1:{self.port}/v1"

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if not self.launchable:
            if not self.base_url:
                raise ValueError("an entry needs either a runtime or a base_url")
            return self
        if self.base_url:
            raise ValueError("base_url is for a server run elsewhere; leave out the runtime")
        missing = [n for n in ("port", "image", "max_model_len", "memory") if not getattr(self, n)]
        if missing:
            raise ValueError(f"missing: {', '.join(missing)}")
        if "@sha256:" not in str(self.image):
            raise ValueError(f"image must be pinned by digest: {self.image}")
        if (self.runtime == "llamacpp") != bool(self.gguf):
            raise ValueError("a llama.cpp entry, and no other, names a gguf file")
        return self


def merge(template: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    merged = template | entry
    for key in _MERGED:
        if template.get(key) is not None and entry.get(key) is not None:
            merged[key] = template[key] | entry[key]
    return merged


class Catalogue(_Strict):
    cache_dir: str | None = None
    memory: Reserve
    templates: dict[str, dict[str, Any]] = Field(default_factory=dict)
    models: dict[str, ModelEntry]

    @model_validator(mode="before")
    @classmethod
    def _expand_templates(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        templates = data.get("templates") or {}
        models = {}
        for name, entry in (data.get("models") or {}).items():
            base = entry.get("extends")
            if base is not None and base not in templates:
                raise ValueError(f"{name} extends an unknown template: {base}")
            models[name] = merge(templates.get(base, {}), entry)
        return data | {"models": models}

    @model_validator(mode="after")
    def _names_and_ports(self) -> Self:
        ports: dict[int, str] = {}
        for name, entry in self.models.items():
            if not _NAME.match(name) or name == "all":
                raise ValueError(f"not a usable model name: {name!r}")
            if entry.port is None:
                continue
            if entry.port in ports:
                raise ValueError(f"{name} and {ports[entry.port]} share port {entry.port}")
            ports[entry.port] = name
        return self

    def get(self, name: str) -> ModelEntry:
        if name not in self.models:
            raise ValueError(f"no model {name!r}; known: {', '.join(self.models)}")
        return self.models[name]


@lru_cache
def get_catalogue() -> Catalogue:
    return Catalogue.model_validate(load_yaml("models"))


def reset_catalogue() -> None:
    get_catalogue.cache_clear()
    clear_config_cache()
