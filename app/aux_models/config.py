"""How a catalogue entry, command-line options and environment variables turn into one server."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from app.core.catalogue import (
    CacheFile,
    CacheServer,
    Catalogue,
    FlagValue,
    ModelEntry,
    merge,
)

CONTAINER_PREFIX = "aie-local-llm-"
# The size of an LMCache server's cache in host memory, in GiB; it replaces the entry's.
CACHE_SIZE_VARIABLE = "LMCACHE_MAX_LOCAL_CPU_SIZE"

_RANGE = re.compile(r"^(\d+)\.\.(\d+)\.\.(\d+)$")


@dataclass(frozen=True)
class Server:
    """Everything needed to start one container."""

    name: str
    description: str
    role: str
    kind: str
    runtime: str
    port: int
    image: str
    model: str
    served_model: str
    revision: str | None
    max_model_len: int
    gpu_gib: float | None
    """``None`` until the launcher works it out from ``gpu_memory_utilization``."""
    host_gib: float
    min_gpu_gib: float | None = None
    startup_gib: float = 0.0
    gpu_memory_utilization: str | None = None
    """``None`` until the launcher works it out from ``gpu_gib``, unless a variable gave it.

    For SGLang it stays ``None``: see ``Launcher.sized``.
    """
    max_num_seqs: int | None = None
    draft_tokens: int = 0
    chat_template: bool = False
    flags: dict[str, FlagValue] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    files: tuple[CacheFile, ...] = ()
    skip_files: tuple[str, ...] = ()
    entrypoint: str | None = None
    command: tuple[str, ...] = ()
    gguf: str | None = None
    base: tuple[str, str] | None = None
    """The pinned model an adapter was trained on, with its revision."""
    fetch_args: tuple[str, ...] = ()
    """What follows ``fetch`` on the command line to download this server's files."""
    unix_socket: bool = False
    """On a Unix socket and without a network, rather than on ``port``."""
    bridge_image: str | None = None
    """The sidecar's image, for a server that cannot listen on a socket itself."""
    cache_server: CacheServer | None = None
    """The LMCache server that runs beside this one, from the same image."""
    ignored: tuple[str, ...] = ()
    """Variables that were set but lost to a named model."""
    warnings: tuple[str, ...] = ()

    @property
    def container(self) -> str:
        return CONTAINER_PREFIX + self.name


@dataclass(frozen=True)
class Options:
    """What the command line adds to an entry."""

    port: int | None = None
    memory_gib: float | None = None
    max_model_len: int | None = None
    model: str | None = None
    text_only: bool = False
    tcp: bool = False
    revision: str | None = None
    gguf: str | None = None
    image: str | None = None


def _slug(model: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "-", model.rsplit("/", 1)[-1].lower()).strip("-.") or "model"


def resolve(
    catalogue: Catalogue,
    name: str,
    *,
    options: Options | None = None,
    env: Mapping[str, str] | None = None,
    env_prefix: str | None = None,
    named: bool = True,
) -> Server:
    """One model's server settings.

    The variables below start with the entry's ``env_prefix``, or with ``env_prefix`` if given.
    ``<PREFIX>{IMAGE,PORT,MAX_MODEL_LEN,GPU_MEMORY_UTILIZATION,EXTRA_ARGS,DRAFT_TOKENS}`` override
    the file; an option wins over its variable.

    With ``named`` (the user asked for this entry), ``<PREFIX>MODEL`` and ``_REVISION`` are ignored
    and reported in ``Server.ignored``. Otherwise ``name`` is only a default: a ``_MODEL`` that an
    entry of the same template lists selects that entry, and any other model runs with the
    template's settings, none of the entry's flags or revision, and needs its memory stated.
    """
    options = options or Options()
    values = env or {}
    entry = catalogue.get(name)
    if not entry.launchable:
        raise ValueError(f"{name} is run elsewhere and is not started from here")
    prefix = env_prefix or entry.env_prefix

    def get(key: str) -> str | None:
        return (values.get(prefix + key) or None) if prefix else None

    keys = ("MODEL", "REVISION", "GGUF")
    ignored = tuple(f"{prefix}{key}" for key in keys if named and get(key))
    model = options.model or (None if named else get("MODEL"))
    revision = options.revision or (None if named else get("REVISION"))
    gguf = options.gguf or (None if named else get("GGUF"))

    asked = name
    adhoc = False
    if (model and model != entry.model) or (gguf and gguf != entry.gguf):
        model = model or entry.model
        listed = next(
            (
                n
                for n, e in catalogue.models.items()
                if e.extends == entry.extends and e.model == model and e.gguf == (gguf or e.gguf)
            ),
            None,
        )
        if listed:
            name, entry = listed, catalogue.models[listed]
        else:
            adhoc = True

    flag_override = get("GPU_MEMORY_UTILIZATION")
    memory = entry.memory
    assert memory is not None  # launchable entries have it
    if adhoc:
        if not entry.extends:
            raise ValueError(f"{name} has no template; add {model} to config/models.yaml")
        if options.memory_gib is None and not flag_override:
            raise ValueError(
                f"{model} is not in config/models.yaml: give its memory with --memory GIB"
                + (f" or {prefix}GPU_MEMORY_UTILIZATION" if prefix else "")
            )
        template = catalogue.templates[entry.extends]
        entry = ModelEntry.model_validate(
            merge(
                template,
                {
                    "extends": entry.extends,
                    "description": f"{model}, not a listed model",
                    "model": model,
                    "port": entry.port,
                    "gguf": gguf or entry.gguf,
                    "memory": memory.model_dump(exclude={"min_gpu_gib"}),
                },
            )
        )
        name = _slug(model or entry.model)
        memory = entry.memory
        assert memory is not None

    flags = dict(entry.flags)
    if options.text_only:
        if entry.text_only_flags is None:
            raise ValueError(f"{name} has no text-only mode")
        flags |= entry.text_only_flags

    draft = str(entry.draft_tokens)
    if entry.draft_tokens or entry.role == "parse":
        draft = get("DRAFT_TOKENS") or draft
        if not (draft.isdecimal() and int(draft) <= 32):
            raise ValueError(f"{prefix}DRAFT_TOKENS must be a number from 0 to 32, got {draft!r}")

    gpu_gib: float | None = options.memory_gib
    if gpu_gib is not None:
        flag_override = None
    elif not flag_override:
        gpu_gib = memory.gpu_gib

    max_model_len = options.max_model_len or int(get("MAX_MODEL_LEN") or 0) or entry.max_model_len
    assert max_model_len and entry.image and entry.runtime and entry.port
    warnings = []
    if max_model_len > (entry.max_model_len or 0):
        warnings.append(
            f"{name}: the memory figures are for {entry.max_model_len} tokens, not {max_model_len}"
        )
    if gpu_gib is not None and memory.min_gpu_gib and gpu_gib < memory.min_gpu_gib:
        warnings.append(f"{name}: below {memory.min_gpu_gib:g} GiB it may not start")

    fetch_args = [asked, "--model", entry.model] if adhoc else [name]
    if adhoc and entry.gguf:
        fetch_args += ["--gguf", entry.gguf]
    if revision and revision != entry.revision:
        fetch_args += ["--revision", revision]

    image = options.image or get("IMAGE") or entry.image
    if image != entry.image:
        fetch_args += ["--image", image]

    cache_server, host_gib = entry.cache_server, memory.host_gib
    if cache_server and (size := values.get(CACHE_SIZE_VARIABLE)):
        if not (re.fullmatch(r"\d+(\.\d+)?", size) and float(size) > 0):
            raise ValueError(f"{CACHE_SIZE_VARIABLE} must be a size in GiB, got {size!r}")
        # A larger cache is counted; a smaller one leaves the entry's figure.
        host_gib += max(0.0, float(size) - cache_server.l1_gib)
        cache_server = cache_server.model_copy(update={"l1_gib": float(size)})

    port = options.port or int(get("PORT") or 0)
    # Asking for a port, by any of the ways, means wanting the server on TCP.
    unix_socket = entry.unix_socket and not (options.tcp or port)

    return Server(
        name=name,
        description=entry.description,
        role=entry.role,
        kind=entry.kind,
        runtime=entry.runtime,
        port=port or entry.port,
        unix_socket=unix_socket,
        image=image,
        bridge_image=entry.bridge_image,
        cache_server=cache_server,
        model=entry.model,
        served_model=entry.served_model,
        revision=revision or entry.revision,
        max_model_len=max_model_len,
        gpu_gib=gpu_gib,
        host_gib=host_gib,
        min_gpu_gib=memory.min_gpu_gib,
        startup_gib=memory.startup_gib,
        gpu_memory_utilization=flag_override,
        max_num_seqs=entry.max_num_seqs,
        draft_tokens=int(draft),
        chat_template=entry.chat_template,
        flags=flags,
        # Split on whitespace only, so that JSON values keep their quotes.
        extra_args=(get("EXTRA_ARGS") or "").split(),
        env={key: values.get(key) or value for key, value in entry.env.items()},
        files=tuple(entry.files),
        skip_files=tuple(entry.skip_files),
        entrypoint=entry.entrypoint,
        command=tuple(entry.command),
        gguf=entry.gguf,
        base=(entry.base_model.model, entry.base_model.revision) if entry.base_model else None,
        fetch_args=tuple(fetch_args),
        ignored=ignored,
        warnings=tuple(warnings),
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
