"""``config/aux-models.yaml``, and how a profile and environment variables turn into one server."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import load_yaml

FlagValue = bool | int | float | str | list[int | str] | dict[str, Any] | None

_RANGE = re.compile(r"^(\d+)\.\.(\d+)\.\.(\d+)$")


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


class Profile(_Strict):
    description: str
    model: str
    revision: str | None = None
    flags: dict[str, FlagValue] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    files: list[CacheFile] = Field(default_factory=list)
    skip_files: list[str] = Field(default_factory=list)
    """Repository paths not to download. The launcher then fetches the rest itself and starts the
    server offline, so the server cannot fetch them either."""


class Service(_Strict):
    kind: Literal["embeddings", "classify", "chat"]
    container: str
    port: int = Field(gt=0, lt=65536)
    image: str
    max_model_len: int = Field(gt=0)
    gpu_memory_utilization: float = Field(gt=0, le=1)
    max_num_seqs: int | None = Field(default=None, gt=0)
    draft_tokens: int = Field(default=0, ge=0, le=32)
    chat_template: bool = False
    flags: dict[str, FlagValue] = Field(default_factory=dict)
    text_only_flags: dict[str, FlagValue] | None = None
    exclusive: bool = False
    """Runs alone: left out of ``up all``, and started only with enough memory free."""
    env_prefix: str | None = None
    """Prefix of the override variables; ``NEMOTRON_<SERVICE>_`` if unset."""
    profile: str
    profiles: dict[str, Profile]

    @field_validator("image")
    @classmethod
    def _pinned(cls, image: str) -> str:
        if "@sha256:" not in image:
            raise ValueError(f"image must be pinned by digest: {image}")
        return image

    @model_validator(mode="after")
    def _default_profile_exists(self) -> Self:
        if self.profile not in self.profiles:
            raise ValueError(f"default profile {self.profile!r} is not one of the profiles")
        return self


class AuxConfig(_Strict):
    cache_dir: str | None = None
    services: dict[str, Service]


def load_config() -> AuxConfig:
    return AuxConfig.model_validate(load_yaml("aux-models"))


@dataclass(frozen=True)
class Server:
    """Everything needed to start one container."""

    service: str
    profile: str
    description: str
    container: str
    port: int
    image: str
    model: str
    revision: str | None
    max_model_len: str
    gpu_memory_utilization: str
    max_num_seqs: int | None
    draft_tokens: int
    chat_template: bool
    flags: dict[str, FlagValue]
    extra_args: list[str]
    ignored: tuple[str, ...] = ()
    """Variables that were set but lost to a named profile."""
    exclusive: bool = False
    env: dict[str, str] = field(default_factory=dict)
    files: tuple[CacheFile, ...] = ()
    skip_files: tuple[str, ...] = ()


def env_prefix(service: str) -> str:
    return f"NEMOTRON_{service.upper()}_"


def resolve(
    config: AuxConfig,
    service: str,
    profile: str | None = None,
    *,
    port: int | None = None,
    text_only: bool = False,
    env: Mapping[str, str] | None = None,
) -> Server:
    """One service's server settings.

    The variables below start with the service's ``env_prefix`` where it has one (``CHAT_``).
    ``NEMOTRON_<SERVICE>_{IMAGE,PORT,MAX_MODEL_LEN,GPU_MEMORY_UTILIZATION,EXTRA_ARGS}`` and
    ``NEMOTRON_PARSE_DRAFT_TOKENS`` override the file, with or without a named ``profile``. The
    ``port`` argument overrides ``_PORT``. The model and its revision are decided as follows.

    With ``profile``: that profile's model and revision. ``NEMOTRON_<SERVICE>_MODEL`` and
    ``_REVISION`` are ignored, and the ones that were set are returned in ``Server.ignored``.

    Without it: a ``_MODEL`` that a profile lists selects that profile; an unlisted one runs with
    the default profile's container name but none of its flags or its revision. ``_REVISION``
    applies.
    """
    if service not in config.services:
        raise ValueError(f"no service {service!r}; known: {', '.join(config.services)}")
    spec = config.services[service]
    values = env or {}
    prefix = spec.env_prefix or env_prefix(service)

    def get(name: str) -> str | None:
        return values.get(prefix + name) or None

    ignored = tuple(prefix + key for key in ("MODEL", "REVISION") if profile and get(key))
    model = None if profile else get("MODEL")
    revision = None if profile else get("REVISION")
    listed = next((n for n, p in spec.profiles.items() if p.model == model), None)
    name = profile or listed or spec.profile
    if name not in spec.profiles:
        raise ValueError(f"{service} has no profile {name!r}; known: {', '.join(spec.profiles)}")
    chosen = spec.profiles[name]
    model = model or chosen.model
    own = model == chosen.model  # another model takes neither this profile's flags nor its revision

    flags = dict(spec.flags)
    if own:
        flags |= chosen.flags
    if text_only:
        if spec.text_only_flags is None:
            raise ValueError(f"{service} has no text-only mode")
        flags |= spec.text_only_flags

    draft = str(spec.draft_tokens)
    if spec.draft_tokens or service == "parse":
        draft = get("DRAFT_TOKENS") or draft
        if not (draft.isdecimal() and int(draft) <= 32):
            raise ValueError(f"{prefix}DRAFT_TOKENS must be a number from 0 to 32, got {draft!r}")

    return Server(
        service=service,
        profile=name,
        description=chosen.description if own else f"{model}, not a listed profile",
        container=spec.container if name == spec.profile else f"{spec.container}-{name}",
        port=port or int(get("PORT") or spec.port),
        image=get("IMAGE") or spec.image,
        model=model,
        revision=revision or (chosen.revision if own else None),
        max_model_len=get("MAX_MODEL_LEN") or str(spec.max_model_len),
        gpu_memory_utilization=get("GPU_MEMORY_UTILIZATION") or str(spec.gpu_memory_utilization),
        max_num_seqs=spec.max_num_seqs,
        draft_tokens=int(draft),
        chat_template=spec.chat_template,
        flags=flags,
        # Split on whitespace only, so that JSON values keep their quotes.
        extra_args=(get("EXTRA_ARGS") or "").split(),
        ignored=ignored,
        exclusive=spec.exclusive,
        env=chosen.env if own else {},
        files=tuple(chosen.files) if own else (),
        skip_files=tuple(chosen.skip_files) if own else (),
    )


def _expand(item: int | str) -> list[str]:
    match = _RANGE.match(str(item))
    if not match:
        return [str(item)]
    first, last, step = map(int, match.groups())
    return [str(n) for n in range(first, last + 1, step)]


def flag_args(flags: Mapping[str, FlagValue]) -> list[str]:
    args: list[str] = []
    for flag, value in flags.items():
        if value is None or value is False:
            continue
        args.append(flag)
        if isinstance(value, dict):
            args.append(json.dumps(value, separators=(",", ":")))
        elif isinstance(value, list):
            args += [n for item in value for n in _expand(item)]
        elif value is not True:
            args.append(str(value))
    return args
