"""What runs for one model: a Compose file rendered from a template for its engine.

The templates in ``templates/`` say which containers exist and how they are isolated. The engine's
own flags are built here and passed in. Nothing here looks at this machine: the launcher gathers
what a file needs and passes it in.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from app.aux_models.config import Server, flag_args

TEMPLATES = Path(__file__).parent / "templates"
# Where each runtime listens inside its container.
INSIDE_PORT = {"vllm": 8000, "sglang": 30000, "llamacpp": 8080}
# Where a container with a socket finds its directory, and the socket's name in it.
SOCKET_INSIDE = "/run/aie"
SOCKET_NAME = "server.sock"
# A sidecar is named after its server's container and labelled with it.
BRIDGE_SUFFIX = "-bridge"
CACHE_SUFFIX = "-cache"
SIDECAR_SUFFIXES = (BRIDGE_SUFFIX, CACHE_SUFFIX)
SIDECAR_LABEL = "aie-local-llm.sidecar-of"
# Where an LMCache server listens, on the loopback address it shares with its server.
CACHE_PORT = 5555


@dataclass(frozen=True)
class Host:
    """What a file says about this machine."""

    uid: int
    gid: int
    user: str
    hf_cache: Path
    cache_dir: Path | None
    template_dir: Path
    """Where the generated chat templates are."""
    socket_dir: Path
    """This model's own directory; used only for a server on a socket."""


def has_bridge(server: Server) -> bool:
    """Whether a sidecar gives this server its socket. SGLang cannot listen on one itself."""
    return server.unix_socket and server.runtime == "sglang"


def sidecars(server: Server) -> list[str]:
    """The names of the containers that run beside this server's."""
    suffixes = [BRIDGE_SUFFIX] if has_bridge(server) else []
    suffixes += [CACHE_SUFFIX] if server.cache_server else []
    return [server.container + suffix for suffix in suffixes]


def _cache_connector() -> str:
    """vLLM's setting for keeping KV caches in the LMCache server beside it."""
    server = {"lmcache.mp.host": "tcp://localhost", "lmcache.mp.port": CACHE_PORT}
    config = {
        "kv_connector": "LMCacheMPConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": server,
    }
    return json.dumps(config, separators=(",", ":"))


def cache_args(server: Server) -> list[str]:
    """What follows ``lmcache`` in the command of the LMCache server."""
    assert server.cache_server is not None
    args = ["server", "--host", "localhost", "--port", str(CACHE_PORT)]
    args += ["--l1-size-gb", f"{server.cache_server.l1_gib:g}", "--eviction-policy", "LRU"]
    return [*args, "--chunk-size", str(server.cache_server.chunk_size)]


def vllm_args(server: Server, *, chat_template: str | None, draft: str | None) -> list[str]:
    """``chat_template`` is a file name; ``draft`` the draft model's path in the container."""
    flags = ["--served-model-name", server.model]
    flags += ["--max-model-len", str(server.max_model_len)]
    flags += ["--gpu-memory-utilization", str(server.gpu_memory_utilization)]
    if server.max_num_seqs:
        flags += ["--max-num-seqs", str(server.max_num_seqs)]
    if server.revision:
        flags += ["--revision", server.revision, "--tokenizer-revision", server.revision]
        if server.flags.get("--trust-remote-code"):
            flags += ["--code-revision", server.revision]
    flags += flag_args(server.flags)
    if server.cache_server:
        flags += ["--kv-transfer-config", _cache_connector()]
    if chat_template:
        flags += ["--chat-template", f"/templates/{chat_template}"]
    if draft:
        config = (
            f'{{"method":"dflash","model":"{draft}",'
            f'"num_speculative_tokens":{server.draft_tokens}}}'
        )
        flags += ["--speculative-config", config]
    listen = ["--uds", f"{SOCKET_INSIDE}/{SOCKET_NAME}"] if server.unix_socket else []
    return [*server.command, server.model, *flags, *server.extra_args, *listen]


def sglang_args(server: Server, *, mem_fraction: str) -> list[str]:
    # With a sidecar, only the sidecar connects, from the same network namespace.
    host = "127.0.0.1" if server.unix_socket else "0.0.0.0"
    args = ["python3", "-m", "sglang.launch_server", "--model-path", server.model]
    args += ["--host", host, "--port", str(INSIDE_PORT["sglang"])]
    args += ["--context-length", str(server.max_model_len)]
    args += ["--mem-fraction-static", mem_fraction]
    if server.revision:
        args += ["--revision", server.revision]
    return [*args, *flag_args(server.flags), *server.extra_args]


def llamacpp_args(server: Server, *, model_file: str) -> list[str]:
    # llama.cpp takes a host ending in ".sock" for a socket path. It goes last, so that it wins.
    tcp = (
        [] if server.unix_socket else ["--host", "0.0.0.0", "--port", str(INSIDE_PORT["llamacpp"])]
    )
    listen = ["--host", f"{SOCKET_INSIDE}/{SOCKET_NAME}"] if server.unix_socket else []
    return [
        *tcp,
        "--model",
        model_file,
        "--alias",
        server.served_model,
        "--ctx-size",
        str(server.max_model_len),
        *flag_args(server.flags),
        *server.extra_args,
        *listen,
    ]


def _quoted(value: object) -> str:
    # A YAML double-quoted string. ``$`` is doubled, or Compose would read it as a variable.
    return json.dumps(str(value), ensure_ascii=False).replace("$", "$$")


# ``finalize`` quotes everything a template writes, so a template cannot forget to.
_environment = Environment(
    loader=FileSystemLoader(TEMPLATES),
    undefined=StrictUndefined,
    finalize=_quoted,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    autoescape=False,
)


def render(server: Server, host: Host, *, command: Sequence[str], labels: Mapping[str, str]) -> str:
    template = _environment.get_template(f"{server.runtime}.compose.yaml.j2")
    return template.render(
        container=server.container,
        image=server.image,
        bridge=server.container + BRIDGE_SUFFIX,
        bridge_image=server.bridge_image,
        sidecar_label=SIDECAR_LABEL,
        cache=server.container + CACHE_SUFFIX if server.cache_server else None,
        cache_command=cache_args(server) if server.cache_server else [],
        port=server.port,
        inside_port=INSIDE_PORT[server.runtime],
        user=f"{host.uid}:{host.gid}",
        username=host.user,
        env=server.env,
        hf_cache=host.hf_cache,
        cache_dir=host.cache_dir,
        template_dir=host.template_dir if server.chat_template else None,
        socket_dir=host.socket_dir if server.unix_socket else None,
        socket_inside=SOCKET_INSIDE,
        socket_name=SOCKET_NAME,
        entrypoint=server.entrypoint,
        command=command,
        labels=labels,
    )
