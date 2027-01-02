"""``config/models.yaml``: every model that can be started or routed to, and the gateway's names.

The gateway and the launcher read the same entries. Reading them starts nothing.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import clear_config_cache, load_yaml

FlagValue = bool | int | float | str | list[int | str] | dict[str, Any] | None
Role = Literal["chat", "decision", "embed", "rerank", "parse"]
ROLES: tuple[Role, ...] = get_args(Role)

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# Merged over the template's mapping; every other setting replaces the template's.
_MERGED = ("flags", "text_only_flags", "env", "memory")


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


class PinnedModel(_Strict):
    """Another repository a server loads, at one revision."""

    model: str
    revision: str = Field(pattern="^[0-9a-f]{40}$")


class MemoryNeed(_Strict):
    gpu_gib: float = Field(gt=0)
    host_gib: float = Field(ge=0)
    min_gpu_gib: float | None = Field(default=None, gt=0)
    startup_gib: float = Field(default=0, ge=0)
    """Memory a server takes before it measures what is free. Only SGLang's sizing needs it."""


class Reserve(_Strict):
    reserve_gib: float = Field(ge=0)


class RateLimit(_Strict):
    """What one key label may use in a minute. A figure left out is not limited."""

    requests_per_minute: int | None = Field(default=None, gt=0)
    tokens_per_minute: int | None = Field(default=None, gt=0)


class ParseLimits(_Strict):
    """What the parse endpoint takes on."""

    max_concurrent: int = Field(default=2, gt=0)
    """Pages sent to the parser at once."""
    max_waiting: int = Field(default=8, ge=0)
    """Requests that may wait for a turn, each holding its upload. More are refused at once."""
    queue_timeout_seconds: float = Field(default=30, ge=0)
    """How long a request waits for its turn."""
    min_available_gib: float = Field(default=4, ge=0)
    """Host memory that must be available for a page to be sent."""
    max_megapixels: float = Field(default=40, gt=0, le=150)
    """Largest image. Above 178 the decoder that reads the size refuses on its own."""


class Gateway(_Strict):
    """Where the gateway listens and how it talks to the model servers."""

    host: str = "127.0.0.1"
    port: int | None = Field(default=None, gt=0, lt=65536)
    timeout_seconds: float = Field(default=600, gt=0)
    """Longest silence from a model server before a request fails."""
    max_connections: int = Field(default=100, gt=0)
    max_upload_mb: float = Field(default=20, gt=0)
    """Largest image the parse endpoint accepts."""
    auto_start: bool = False
    """Start a stopped model for any request, not only one that asks."""
    idle_eviction_seconds: float = Field(default=900, ge=0)
    """How long a model must be unused before it may be stopped to make room."""
    startup_timeout_seconds: float = Field(default=600, gt=0)
    """How long a request waits for its model to load."""
    require_auth: bool = False
    """Refuse to start without an API key, even on a loopback address."""
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost", "::1"])
    """Names a request's Host header may use, besides ``host``."""
    allowed_origins: list[Annotated[str, Field(pattern=r"^https?://[^/\s]+$")]] = Field(
        default_factory=list
    )
    """Web origins, besides the gateway's own, whose requests are accepted."""
    rate_limits: dict[str, RateLimit] = Field(default_factory=dict)
    """By key label."""
    parse: ParseLimits = Field(default_factory=ParseLimits)


class Alias(_Strict):
    """A stable name a client can send; the model behind it is chosen here."""

    model: str
    default_params: dict[str, Any] = Field(default_factory=dict)


class CacheServer(_Strict):
    """A second container running ``lmcache server``, which keeps KV caches in host memory."""

    l1_gib: float = Field(gt=0)
    """The size of that cache. LMCache calls the unit GB."""
    chunk_size: int = Field(default=256, gt=0)
    """Tokens in each piece of the cache that is stored and loaded."""


class ModelEntry(_Strict):
    description: str
    role: Role
    kind: Literal["embeddings", "classify", "chat", "systemone"]
    model: str
    extends: str | None = None
    runtime: Literal["vllm", "sglang", "llamacpp"] | None = None
    base_url: str | None = None
    """Set only for a server run elsewhere, which the launcher never starts."""
    revision: str | None = None
    base_model: PinnedModel | None = None
    """For an adapter: the model it was trained on."""
    port: int | None = Field(default=None, gt=0, lt=65536)
    image: str | None = None
    max_model_len: int | None = Field(default=None, gt=0)
    memory: MemoryNeed | None = None
    env_prefix: str | None = None
    entrypoint: str | None = None
    command: list[str] = Field(default_factory=list)
    """Arguments between the image and the model."""
    gguf: str | None = None
    unix_socket: bool = False
    """The server listens on a Unix socket and has no network."""
    bridge_image: str | None = None
    """For SGLang on a socket: the image of the sidecar that gives it one."""
    cache_server: CacheServer | None = None
    """For vLLM: keep KV caches in an LMCache server beside it."""
    flags: dict[str, FlagValue] = Field(default_factory=dict)
    text_only_flags: dict[str, FlagValue] | None = None
    env: dict[str, str] = Field(default_factory=dict)
    files: list[CacheFile] = Field(default_factory=list)
    skip_files: list[str] = Field(default_factory=list)
    """Repository paths not to download."""
    chat_template: bool = False
    draft_tokens: int = Field(default=0, ge=0, le=32)
    max_num_seqs: int | None = Field(default=None, gt=0)
    default_params: dict[str, Any] = Field(default_factory=dict)
    """Request fields the gateway adds when the caller does not send them."""
    input_format: Literal["nemotron"] | None = None
    """How the gateway formats embedding input that states its ``input_type``."""
    auto_start: bool = False
    """The gateway may start this model for a request, and stop it again to make room."""
    fallbacks: list[str] = Field(default_factory=list)
    """Entries that answer instead, in order, when this one cannot. Chat and embedding only."""
    vector_space: str | None = None
    """Embedding entries with the same value produce vectors that can be mixed."""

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
            if self.auto_start:
                raise ValueError("auto_start is for a model this repository starts")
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
        if self.unix_socket and self.runtime == "sglang":
            if "@sha256:" not in str(self.bridge_image):
                raise ValueError("SGLang on a socket needs a bridge_image pinned by digest")
        if self.cache_server and self.runtime != "vllm":
            raise ValueError("cache_server is for a vLLM server")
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
    socket_dir: str = "~/.cache/aie-local-llm-sockets"
    """One directory per model on a Unix socket. Not inside ``cache_dir``, which every model
    container can write to."""
    compose_dir: str = "~/.cache/aie-local-llm-compose"
    """The Compose file written for each model. Not inside ``cache_dir`` either."""
    memory: Reserve
    gateway: Gateway = Field(default_factory=Gateway)
    aliases: dict[str, Alias] = Field(default_factory=dict)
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
        if self.gateway.port in ports:
            raise ValueError(f"{ports[self.gateway.port]} uses the gateway's port")
        return self

    @model_validator(mode="after")
    def _sockets_apart(self) -> Self:
        for key, directory in (("socket_dir", self.socket_dir), ("compose_dir", self.compose_dir)):
            if self.cache_dir and Path(directory).is_relative_to(self.cache_dir):
                raise ValueError(f"{key} must be outside cache_dir")
        return self

    @model_validator(mode="after")
    def _aliases(self) -> Self:
        model_ids = {entry.served_model for entry in self.models.values()}
        for name, alias in self.aliases.items():
            if not _NAME.match(name):
                raise ValueError(f"not a usable alias: {name!r}")
            if name in self.models or name in model_ids:
                raise ValueError(f"alias {name} hides a model of the same name")
            if alias.model not in self.models:
                raise ValueError(f"alias {name} points at an unknown model: {alias.model}")
        return self

    @model_validator(mode="after")
    def _fallbacks(self) -> Self:
        for name, entry in self.models.items():
            if not entry.fallbacks:
                continue
            if entry.role not in ("chat", "embed"):
                raise ValueError(f"{name}: only chat and embedding models take fallbacks")
            if len(set(entry.fallbacks)) < len(entry.fallbacks) or name in entry.fallbacks:
                raise ValueError(f"{name}: a fallback is another model, listed once")
            for other in entry.fallbacks:
                target = self.models.get(other)
                if target is None:
                    raise ValueError(f"{name}: unknown fallback: {other}")
                if target.role != entry.role:
                    raise ValueError(f"{name}: fallback {other} has another role")
                same = entry.vector_space and entry.vector_space == target.vector_space
                if entry.role == "embed" and not same:
                    raise ValueError(f"{name}: fallback {other} needs the same vector_space")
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
