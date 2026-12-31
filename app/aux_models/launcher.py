"""Start, watch and stop the model containers.

Every container started here carries labels, ``aie-local-llm.name`` among them, with the memory it
was planned with. A server either publishes its port on 127.0.0.1 only, or has no network at all and
listens on a Unix socket in a directory of its own. ``HF_TOKEN`` is passed by name, and only to
containers that have a network.

Before a start the launcher checks that the model fits, and only one model loads at a time.
"""

from __future__ import annotations

import dataclasses
import getpass
import hashlib
import json
import math
import os
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from app.aux_models.config import Server, flag_args
from app.aux_models.memory import Account, HostMemory, Need, Row, container_usage, read_memory
from app.aux_models.queue import Queue, Ticket
from app.core import unix_sockets
from app.core.config import REPO_ROOT
from bench.aux_identity import gpu_memory_mib
from bench.serve_bench import wait_ready

LABEL = "aie-local-llm"
NAME_LABEL = f"{LABEL}.name"
MODEL_LABEL = f"{LABEL}.model"
ROLE_LABEL = f"{LABEL}.role"
PORT_LABEL = f"{LABEL}.port"
SOCKET_LABEL = f"{LABEL}.socket"
GPU_LABEL = f"{LABEL}.gpu-gib"
HOST_LABEL = f"{LABEL}.host-gib"
# Set on containers a program started on its own, so that only those are ever stopped by it.
STARTED_LABEL = f"{LABEL}.started-by"
RUNTIME_LABEL = f"{LABEL}.runtime"
# The benchmark reads the served template from here.
TEMPLATE_DIR = REPO_ROOT / "docker/nemotron-rerank/.generated"
# Where each runtime listens inside its container.
_INSIDE_PORT = {"vllm": 8000, "sglang": 30000, "llamacpp": 8080}
# Where a server with a socket finds its directory inside the container.
_SOCKET_INSIDE = "/run/aie"
_SOCKET_NAME = "server.sock"
# The longest path a Unix socket can have, in bytes.
_SOCKET_PATH_MAX = 107
# How much of a failed server's log is read, and how much of one of its lines is reported.
_LOG_BYTES = 200_000
_LINE_CHARS = 500

_TEMPLATE_SCRIPT = """
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], revision=sys.argv[2] or None)
with open(sys.argv[3], "w") as f:
    f.write(tok.chat_template)
"""
_DOWNLOAD_SCRIPT = (
    "import sys; from huggingface_hub import snapshot_download as get; "
    "get(sys.argv[1], revision=sys.argv[2] or None, ignore_patterns=sys.argv[3:] or None)"
)


class LauncherError(RuntimeError):
    """A problem to report to the user, without a traceback."""


Run = Callable[..., "subprocess.CompletedProcess[str]"]


def run_command(args: Sequence[str], *, show: bool = False) -> subprocess.CompletedProcess[str]:
    """Run a command; ``show`` lets its output through (downloads and pulls take a while)."""
    return subprocess.run(list(args), capture_output=not show, text=True, check=False)


def fetch(url: str) -> bytes:
    response = httpx.get(url, timeout=120, follow_redirects=True)
    response.raise_for_status()
    return response.content


def port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


class Log(Protocol):
    """A container's output, collected from when it was asked for."""

    def read(self) -> str: ...

    def close(self) -> None: ...


class FollowedLog:
    """What a command prints, kept in a file as it arrives.

    ``--rm`` removes a failed container together with its log, so the log has to be followed
    while the server starts.
    """

    def __init__(self, args: Sequence[str]) -> None:
        self._file = tempfile.TemporaryFile()
        self._process = subprocess.Popen(list(args), stdout=self._file, stderr=subprocess.STDOUT)

    def read(self, timeout_s: float = 10) -> str:
        """The end of the output, once the command has finished or ``timeout_s`` has passed."""
        try:
            self._process.wait(timeout_s)
        except subprocess.TimeoutExpired:
            pass
        size = self._file.seek(0, os.SEEK_END)
        self._file.seek(max(0, size - _LOG_BYTES))
        return self._file.read().decode(errors="replace")

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._file.close()


def follow_log(name: str) -> Log:
    return FollowedLog(["docker", "logs", "--follow", name])


def _why(log: str) -> str:
    """The last lines that name an error, or else the last lines."""
    lines = [line for line in log.splitlines() if line.strip()]
    errors = [line for line in lines if "Error" in line]
    return "\n".join(line[:_LINE_CHARS] for line in (errors or lines)[-5:])


def _fraction(gib: float, of: float) -> str:
    # Rounded up: a fraction a little too small can stop a server from starting.
    return f"{math.ceil(gib / of * 10_000) / 10_000:g}"


def healthy(at: int | str) -> bool:
    """Whether the server on this port, or on the socket at this path, answers."""
    try:
        if isinstance(at, str):
            with httpx.Client(transport=httpx.HTTPTransport(uds=at), timeout=2) as client:
                return client.get("http://localhost/health").status_code == 200
        return httpx.get(f"http://127.0.0.1:{at}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def wait_for_server(base_url: str, started_at: float, timeout_s: float, interval_s: float) -> float:
    """``wait_ready``, which can also reach a server on a Unix socket."""
    with httpx.Client(mounts=unix_sockets.mounts()) as client:
        return wait_ready(base_url, started_at, timeout_s, interval_s, get=client.get)


@dataclass
class Container:
    name: str
    """The container's name; ``model_name`` is the catalogue's."""
    model_name: str
    model: str
    role: str
    port: str
    gpu_gib: str
    host_gib: str
    state: str
    ports: str
    started_by: str = ""
    runtime: str = ""
    socket: str = ""
    """The path of its socket on this machine; empty for a server on a port."""

    @property
    def at(self) -> int | str | None:
        """Its socket's path, or else its port."""
        if self.socket:
            return self.socket
        return int(self.port) if self.port.isdecimal() else None


def _gib(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 0.0


def _need(server: Server) -> Need:
    assert server.gpu_gib is not None  # sized
    return Need(server.name, server.gpu_gib, server.host_gib, server.min_gpu_gib)


class Launcher:
    def __init__(
        self,
        cache_dir: str | None = None,
        *,
        reserve_gib: float = 8.0,
        run: Run = run_command,
        home: Path | None = None,
        template_dir: Path = TEMPLATE_DIR,
        in_use: Callable[[int], bool] = port_in_use,
        ready: Callable[..., float] = wait_for_server,
        echo: Callable[[str], None] = print,
        memory: Callable[[], HostMemory] = read_memory,
        usage: Callable[[str], tuple[float | None, float | None]] = container_usage,
        alive: Callable[[int | str], bool] = healthy,
        download: Callable[[str], bytes] = fetch,
        sleep: Callable[[float], None] = time.sleep,
        follow: Callable[[str], Log] = follow_log,
        clock: Callable[[], float] = time.monotonic,
        offline: bool = False,
        started_by: str | None = None,
        socket_dir: str = "~/.cache/aie-local-llm-sockets",
    ) -> None:
        """With ``offline``, nothing is pulled or downloaded: a model whose image or files are
        not on this machine is not started, and its server runs without access to Hugging Face.
        """
        self.home = home or Path.home()
        self.cache_dir = self._expand(cache_dir) if cache_dir else None
        self.hf_cache = self.home / ".cache/huggingface"
        self.socket_dir = self._expand(socket_dir)
        self.template_dir = template_dir
        self.reserve_gib = reserve_gib
        self.queue = Queue((self.cache_dir or self.home / ".cache/aie-local-llm") / "queue")
        self._run = run
        self._in_use = in_use
        self._ready = ready
        self.echo = echo
        self._memory = memory
        self._usage = usage
        self._alive = alive
        self._fetch = download
        self._sleep = sleep
        self._follow = follow
        self._clock = clock
        self.offline = offline
        self.started_by = started_by

    def _expand(self, path: str) -> Path:
        return self.home / path[2:] if path.startswith("~/") else Path(path).resolve()

    def _docker(self, *args: str, show: bool = False) -> str:
        proc = self._run(["docker", *args], show=show)
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip()[:500]
            raise LauncherError(f"docker {args[0]} failed: {detail}")
        return proc.stdout or ""

    # ------------------------------------------------------------------------------------------
    # Building the command
    # ------------------------------------------------------------------------------------------

    def _as_user(self, *, token: bool = True) -> list[str]:
        """Options for a container that writes to the host's caches as the calling user.

        Without ``token``, for a container that could not use it.
        """
        return [
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-e",
            "HF_HOME=/hf-cache",
            "-v",
            f"{self.hf_cache}:/hf-cache",
            *(["-e", "HF_TOKEN"] if token else []),
        ]

    def template_name(self, server: Server) -> str:
        model = server.model.replace("/", "--")
        return f"reranker_chat_template.{model}.{server.revision or 'main'}.jinja"

    def _draft_dir(self, server: Server, revision: str) -> Path:
        repo = f"models--{server.model.replace('/', '--')}"
        return self.hf_cache / "hub" / repo / "snapshots" / revision / "dflash2"

    def _cached_revision(self, server: Server) -> str | None:
        if server.revision:
            return server.revision
        ref = self.hf_cache / "hub" / f"models--{server.model.replace('/', '--')}" / "refs/main"
        return ref.read_text().strip() if ref.is_file() else None

    def sized(self, server: Server) -> Server:
        """``server`` with its memory in GiB and, for vLLM, its fraction of the GPU's memory.

        SGLang takes its fraction of the memory it finds free while starting, not of all of it, so
        that one is worked out as the command is built.
        """
        free_based = server.runtime == "sglang"
        if server.gpu_gib is not None and (server.gpu_memory_utilization or free_based):
            return server
        memory = self._memory()
        if server.gpu_memory_utilization is not None:
            of = memory.free_as_measured(server.startup_gib) if free_based else memory.gpu_total
            gib = float(server.gpu_memory_utilization) * of
            return dataclasses.replace(server, gpu_gib=round(gib, 1))
        assert server.gpu_gib is not None
        fraction = _fraction(server.gpu_gib, memory.gpu_total)
        return dataclasses.replace(server, gpu_memory_utilization=fraction)

    def _labels(self, server: Server) -> list[str]:
        labels = {
            NAME_LABEL: server.name,
            MODEL_LABEL: server.served_model,
            ROLE_LABEL: server.role,
            RUNTIME_LABEL: server.runtime,
            PORT_LABEL: "" if server.unix_socket else server.port,
            GPU_LABEL: f"{server.gpu_gib:g}",
            HOST_LABEL: f"{server.host_gib:g}",
        }
        if server.unix_socket:
            labels[SOCKET_LABEL] = str(self.socket_path(server))
        if self.started_by:
            labels[STARTED_LABEL] = self.started_by
        return [arg for key, value in labels.items() for arg in ("--label", f"{key}={value}")]

    def _gguf_path(self, server: Server) -> Path:
        repo = self.hf_cache / "hub" / f"models--{server.model.replace('/', '--')}"
        found = sorted(repo.glob(f"snapshots/*/{server.gguf}"))
        if not found:
            raise LauncherError(
                f"{server.gguf} from {server.model} is not in the Hugging Face cache; download it "
                "first:\n  uvx --from 'huggingface_hub[cli]' hf download "
                f"{server.model} {server.gguf}"
            )
        return found[0]

    def socket_path(self, server: Server) -> Path:
        return self.socket_dir / server.name / _SOCKET_NAME

    def _where(self, server: Server) -> int | str:
        return str(self.socket_path(server)) if server.unix_socket else server.port

    def command(self, server: Server) -> list[str]:
        """The ``docker run`` arguments for this server."""
        server = self.sized(server)
        head = ["run", "-d", "--rm", "--name", server.container, *self._labels(server)]
        head += ["--gpus", "all", *(["--pull", "never"] if self.offline else [])]
        if server.unix_socket:
            publish = ["--network", "none"]
        else:
            publish = ["-p", f"127.0.0.1:{server.port}:{_INSIDE_PORT[server.runtime]}"]
        if server.runtime == "llamacpp":
            return [*head, *publish, *self._llamacpp(server)]

        mounts: list[str] = []
        if self.cache_dir:
            mounts += ["-v", f"{self.cache_dir}:/tmp/.cache"]
        if server.chat_template:
            mounts += ["-v", f"{self.template_dir}:/templates:ro"]
        listen: list[str] = []
        if server.unix_socket:
            mounts += ["-v", f"{self.socket_path(server).parent}:{_SOCKET_INSIDE}"]
            listen = ["--uds", f"{_SOCKET_INSIDE}/{_SOCKET_NAME}"]
        offline = server.skip_files or server.unix_socket or self.offline
        options = [
            *head,
            "--ipc=host",
            *publish,
            "-e",
            f"USER={getpass.getuser()}",
            *[arg for key, value in server.env.items() for arg in ("-e", f"{key}={value}")],
            *(["-e", "HF_HUB_OFFLINE=1"] if offline else []),
            *self._as_user(token=not server.unix_socket),
            *mounts,
        ]
        if server.entrypoint:
            options += ["--entrypoint", server.entrypoint]
        build = self._sglang if server.runtime == "sglang" else self._vllm
        return [*options, server.image, *build(server), *server.extra_args, *listen]

    def _vllm(self, server: Server) -> list[str]:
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
        if server.chat_template:
            flags += ["--chat-template", f"/templates/{self.template_name(server)}"]
        if server.draft_tokens:
            revision = self._cached_revision(server) or "<revision>"
            path = self._draft_dir(server, revision).relative_to(self.hf_cache)
            config = (
                f'{{"method":"dflash","model":"/hf-cache/{path}",'
                f'"num_speculative_tokens":{server.draft_tokens}}}'
            )
            flags += ["--speculative-config", config]
        return [*server.command, server.model, *flags]

    def _sglang(self, server: Server) -> list[str]:
        args = ["python3", "-m", "sglang.launch_server", "--model-path", server.model]
        args += ["--host", "0.0.0.0", "--port", str(_INSIDE_PORT["sglang"])]
        args += ["--context-length", str(server.max_model_len)]
        fraction = server.gpu_memory_utilization
        if fraction is None:
            assert server.gpu_gib is not None  # sized
            free = self._memory().free_as_measured(server.startup_gib)
            # All of it where that is not enough, as with --force.
            fraction = _fraction(server.gpu_gib, free) if server.gpu_gib < free else "1"
        args += ["--mem-fraction-static", fraction]
        if server.revision:
            args += ["--revision", server.revision]
        return args + flag_args(server.flags)

    def _llamacpp(self, server: Server) -> list[str]:
        """Options, image and arguments; the model file is read from the read-only cache."""
        path = self._gguf_path(server).relative_to(self.hf_cache)
        return [
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-v",
            f"{self.hf_cache}:/hf:ro",
            server.image,
            "--host",
            "0.0.0.0",
            "--port",
            str(_INSIDE_PORT["llamacpp"]),
            "--model",
            f"/hf/{path}",
            "--alias",
            server.served_model,
            "--ctx-size",
            str(server.max_model_len),
            *flag_args(server.flags),
            *server.extra_args,
        ]

    # ------------------------------------------------------------------------------------------
    # Preparing what the server needs
    # ------------------------------------------------------------------------------------------

    def _pull_if_missing(self, image: str) -> None:
        if self._run(["docker", "image", "inspect", image], show=False).returncode != 0:
            self.echo(f"Pulling {image}...")
            self._docker("pull", image, show=True)

    def _prepare_template(self, server: Server) -> None:
        """Write the model's chat template. Without a revision the repository can move: redo it."""
        name = self.template_name(server)
        target = self.template_dir / name
        if server.revision and target.is_file() and target.stat().st_size:
            return
        self.template_dir.mkdir(parents=True, exist_ok=True)
        self.echo(f"Generating the chat template for {server.model}...")
        offline = ["--pull", "never", "--network", "none", "-e", "HF_HUB_OFFLINE=1"]
        self._docker(
            "run",
            "--rm",
            *(offline if self.offline else []),
            *self._as_user(),
            "-v",
            f"{self.template_dir}:/out",
            "--entrypoint",
            "python3",
            server.image,
            "-c",
            _TEMPLATE_SCRIPT,
            server.model,
            server.revision or "",
            f"/out/{name}",
            show=True,
        )

    def _draft_cached(self, server: Server) -> bool:
        revision = self._cached_revision(server)
        return bool(
            revision and (self._draft_dir(server, revision) / "model.safetensors").is_file()
        )

    def _prepare_draft(self, server: Server) -> None:
        """vLLM loads the draft model from a local folder, so it must be cached first."""
        if self._draft_cached(server):
            return
        self.echo(f"Downloading {server.model}, including its draft model...")
        self._docker(
            "run",
            "--rm",
            *self._as_user(),
            "--entrypoint",
            "python3",
            server.image,
            "-c",
            _DOWNLOAD_SCRIPT,
            server.model,
            server.revision or "",
            show=True,
        )
        if not self._draft_cached(server):
            raise LauncherError(
                f"{server.model} has no draft model; set NEMOTRON_PARSE_DRAFT_TOKENS=0"
            )

    def _model_cached(self, server: Server) -> bool:
        """Whether every weight file and the tokenizer of this revision are in the cache."""
        revision = self._cached_revision(server)
        if not revision:
            return False
        repo = f"models--{server.model.replace('/', '--')}"
        snapshot = self.hf_cache / "hub" / repo / "snapshots" / revision
        index = snapshot / "model.safetensors.index.json"
        weights = (
            set(json.loads(index.read_text())["weight_map"].values())
            if index.is_file()
            else {"model.safetensors"}
        )
        needed = weights | {"config.json", "tokenizer.json", "tokenizer_config.json"}
        return all((snapshot / name).is_file() for name in needed)

    def _prepare_model(self, server: Server) -> None:
        """A server started offline needs the model in the cache first."""
        if not server.skip_files or self._model_cached(server):
            return
        skipped = ", ".join(server.skip_files)
        self.echo(f"Downloading {server.model}, without {skipped}...")
        self._docker(
            "run",
            "--rm",
            *self._as_user(),
            "--entrypoint",
            "python3",
            server.image,
            "-c",
            _DOWNLOAD_SCRIPT,
            server.model,
            server.revision or "",
            *server.skip_files,
            show=True,
        )
        if not self._model_cached(server):
            raise LauncherError(
                f"{server.model} is still incomplete in the cache after downloading"
            )

    def _prepare_files(self, server: Server) -> None:
        for wanted in server.files:
            if not self.cache_dir:
                raise LauncherError(f"{server.name} needs a cache_dir for {wanted.path}")
            target = self.cache_dir / wanted.path
            if (
                target.is_file()
                and hashlib.sha256(target.read_bytes()).hexdigest() == wanted.sha256
            ):
                continue
            self.echo(f"Downloading {wanted.url}...")
            try:
                data = self._fetch(wanted.url)
            except httpx.HTTPError as exc:
                raise LauncherError(f"could not download {wanted.url}: {exc}") from exc
            if hashlib.sha256(data).hexdigest() != wanted.sha256:
                raise LauncherError(f"{wanted.url} does not match its recorded checksum")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            partial.write_bytes(data)
            partial.replace(target)

    def _complete(self, snapshot: Path) -> bool:
        """Whether a cached revision has its weights, tokenizer and configuration.

        An adapter also needs some revision of the model it was trained on.
        """
        index = snapshot / "model.safetensors.index.json"
        if index.is_file():
            weights = set(json.loads(index.read_text())["weight_map"].values())
        else:
            weights = {p.name for p in snapshot.glob("*.safetensors")}
        if not weights or not all((snapshot / name).is_file() for name in weights):
            return False
        if not (snapshot / "tokenizer_config.json").is_file():
            return False
        adapter = snapshot / "adapter_config.json"
        if not adapter.is_file():
            return (snapshot / "config.json").is_file()
        base = str(json.loads(adapter.read_text()).get("base_model_name_or_path") or "")
        cached = self.hf_cache / "hub" / f"models--{base.replace('/', '--')}" / "snapshots"
        return bool(base) and any(self._complete(s) for s in cached.glob("*"))

    def _weights_cached(self, server: Server) -> bool:
        revision = self._cached_revision(server)
        repo = self.hf_cache / "hub" / f"models--{server.model.replace('/', '--')}"
        return bool(revision) and self._complete(repo / "snapshots" / str(revision))

    def missing(self, server: Server) -> str | None:
        """What a start would have to pull or download first; ``None`` if nothing."""
        if self._run(["docker", "image", "inspect", server.image], show=False).returncode != 0:
            return "its image is not on this machine"
        if server.runtime == "llamacpp":
            try:
                self._gguf_path(server)
            except LauncherError:
                return "its model file is not in the cache"
            return None
        if not self._weights_cached(server):
            return "its weights are not all in the cache"
        if server.draft_tokens and not self._draft_cached(server):
            return "its draft model is not in the cache"
        for wanted in server.files:
            target = self.cache_dir / wanted.path if self.cache_dir else None
            if not target or not target.is_file():
                return "a file it needs is not in the cache"
        return None

    def _prepare(self, server: Server) -> None:
        """Pull and download what the start needs; none of it loads a model."""
        self.hf_cache.mkdir(parents=True, exist_ok=True)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)  # or Docker creates it as root
        if self.offline:
            if reason := self.missing(server):
                raise LauncherError(f"{server.name}: {reason}")
            if server.chat_template:
                self._prepare_template(server)
            return
        if server.runtime == "llamacpp":
            self._gguf_path(server)
        self._pull_if_missing(server.image)
        if server.chat_template:
            self._prepare_template(server)
        if server.draft_tokens:
            self._prepare_draft(server)
        self._prepare_files(server)
        self._prepare_model(server)
        if server.unix_socket and not self._weights_cached(server):
            revision = f" --revision {server.revision}" if server.revision else ""
            raise LauncherError(
                f"{server.name}: its weights are not all in the cache, and it runs without a "
                "network. Download them first:\n  uvx --from 'huggingface_hub[cli]' hf download "
                f"{server.model}{revision}"
            )

    # ------------------------------------------------------------------------------------------
    # What is running, and what fits
    # ------------------------------------------------------------------------------------------

    def containers(self, names: Sequence[str] | None = None) -> list[Container]:
        """Containers started by this launcher, or by its printed command."""
        labels = [NAME_LABEL, MODEL_LABEL, ROLE_LABEL, PORT_LABEL, GPU_LABEL, HOST_LABEL]
        fields = [
            "{{.Names}}",
            *[f'{{{{.Label "{label}"}}}}' for label in labels],
            "{{.State}}",
            "{{.Ports}}",
            f'{{{{.Label "{STARTED_LABEL}"}}}}',
            f'{{{{.Label "{RUNTIME_LABEL}"}}}}',
        ]
        fields.append(f'{{{{.Label "{SOCKET_LABEL}"}}}}')
        filters = ["--filter", f"label={NAME_LABEL}"]
        out = self._docker("ps", "-a", *filters, "--format", "\t".join(fields))
        found = [Container(*line.split("\t")) for line in out.splitlines() if line]
        return [c for c in found if names is None or c.model_name in names]

    def state(self, container: Container) -> str:
        """``running`` once the server answers, ``loading`` until then."""
        at = container.at
        answers = at is not None and self._alive(at)
        return "running" if answers else "loading"

    def queued(self) -> set[str]:
        """Names of the launches waiting for their turn."""
        return {ticket.name for ticket in self.queue.tickets()}

    def account(self, before: int | None = None) -> Account:
        """What running, loading and queued models hold or will take.

        ``before`` leaves out the launches queued at that number or later.
        """
        rows = []
        containers = [c for c in self.containers() if c.state not in ("exited", "dead")]
        for container in containers:
            gpu, host = self._usage(container.name)
            rows.append(
                Row(
                    container.model_name,
                    self.state(container),
                    _gib(container.gpu_gib),
                    _gib(container.host_gib),
                    gpu or 0.0,
                    host or 0.0,
                )
            )
        started = {c.model_name for c in containers}
        rows += [
            Row(t.name, "queued", t.gpu_gib, t.host_gib)
            for t in self.queue.tickets()
            if t.name not in started and (before is None or t.number < before)
        ]
        return Account(self._memory(), self.reserve_gib, rows)

    def check(self, servers: Sequence[Server]) -> list[str]:
        """The accounts and, if ``servers`` are given, whether they fit."""
        account = self.account()
        lines = account.table()
        if servers:
            sized = [self.sized(s) for s in servers]
            lines += ["", *[w for s in sized for w in s.warnings]]
            lines += account.verdict([_need(s) for s in sized])
        return lines

    def _refuse_unless_fits(self, account: Account, servers: Sequence[Server]) -> None:
        needs = [_need(s) for s in servers]
        total = Need("", sum(n.gpu_gib for n in needs), sum(n.host_gib for n in needs))
        if account.shortfall(total):
            report = [*account.table(), "", *account.verdict(needs)]
            raise LauncherError("not started.\n" + "\n".join(report))

    # ------------------------------------------------------------------------------------------
    # up, wait, down, status
    # ------------------------------------------------------------------------------------------

    def _exists(self, name: str) -> bool:
        return bool(self._docker("ps", "-aq", "--filter", f"name=^{name}$").strip())

    def _refuse_if_taken(self, server: Server) -> None:
        if self._exists(server.container):
            raise LauncherError(
                f"{server.container} already exists; stop it first (down, or bash docker/stop.sh)"
            )
        if not server.unix_socket and self._in_use(server.port):
            raise LauncherError(
                f"port {server.port} is in use; stop what holds it (status) or pass --port"
            )

    def up(
        self,
        servers: Sequence[Server],
        *,
        force: bool = False,
        wait: bool = True,
        timeout_s: float = 600,
        queue_timeout_s: float = 3600,
    ) -> None:
        """Start the servers one after another, each once it is at the head of the queue.

        Refused if they do not fit, unless ``force``. With ``wait``, returns once each answers.
        """
        names = [s.name for s in servers]
        ports = [s.port for s in servers]
        if len(set(names)) < len(names) or len(set(ports)) < len(ports):
            raise LauncherError("each model once, and on its own port")
        for server in servers:
            self._refuse_if_taken(server)
        servers = [self.sized(s) for s in servers]
        for warning in [w for s in servers for w in s.warnings]:
            self.echo(warning)

        with self.queue.lock():
            queued = [t.name for t in self.queue.tickets() if t.name in names]
            if queued:
                raise LauncherError(f"already queued: {', '.join(queued)}")
            if not force:
                self._refuse_unless_fits(self.account(), servers)
            tickets = [self.queue.join(s.name, s.gpu_gib or 0, s.host_gib) for s in servers]
        try:
            for server, ticket in zip(servers, tickets, strict=True):
                self.echo(f"{server.name}: {server.description}")
                self._prepare(server)
                self._wait_turn(ticket, queue_timeout_s)
                if not force:
                    self._refuse_unless_fits(self.account(before=ticket.number), [server])
                self._start(server)
                if wait:
                    self.wait(server.container, self._where(server), timeout_s)
                self.queue.leave(ticket)
        finally:
            for ticket in tickets:
                self.queue.leave(ticket)

    def _wait_turn(self, ticket: Ticket, timeout_s: float, interval_s: float = 5) -> None:
        """Return once nothing is queued ahead and no model is loading."""
        started = self._clock()
        said = ""
        while True:
            ahead = [t.name for t in self.queue.tickets() if t.number < ticket.number]
            loading = [c.model_name for c in self.containers() if self.state(c) == "loading"]
            if not ahead and not loading:
                return
            holder = (loading or ahead)[0]
            state = "loading" if loading else "queued"
            message = f"{ticket.name}: waiting for {holder} ({state}); position {len(ahead) + 1}"
            if message != said:
                self.echo(message)
                said = message
            if self._clock() - started >= timeout_s:
                raise LauncherError(
                    f"{ticket.name}: gave up after {timeout_s:.0f} s; {holder} is still {state}"
                )
            self._sleep(interval_s)

    def _start(self, server: Server) -> None:
        self._refuse_if_taken(server)  # again: the wait may have been long
        if server.unix_socket:
            self._start_on_socket(server)
            return
        self._docker(*self.command(server))

        published = self._docker("port", server.container).split()
        hosts = [p for p in published if ":" in p]
        if not hosts or any(not p.startswith("127.0.0.1:") for p in hosts):
            self._docker("stop", server.container)
            raise LauncherError(f"stopped {server.container}: published beyond loopback: {hosts}")
        self.echo(f"Started {server.container} on 127.0.0.1:{server.port} ({server.served_model})")

    def _start_on_socket(self, server: Server) -> None:
        path = self.socket_path(server)
        if len(os.fsencode(path)) > _SOCKET_PATH_MAX:
            raise LauncherError(
                f"{path} is too long for a socket; set a shorter socket_dir in config/models.yaml"
            )
        # Docker would create a missing directory as root, and others must not reach the socket.
        for directory in (self.socket_dir, path.parent):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            directory.chmod(0o700)
        path.unlink(missing_ok=True)  # a stopped server leaves it, and vLLM will not replace it
        self._docker(*self.command(server))

        network = self._docker(
            "inspect", "-f", "{{.HostConfig.NetworkMode}}", server.container
        ).strip()
        if network != "none":
            self._docker("stop", server.container)
            raise LauncherError(f"stopped {server.container}: it has a network ({network})")
        self.echo(
            f"Started {server.container} without a network, on {path} ({server.served_model})"
        )

    def wait(
        self, name: str, at: int | str, timeout_s: float = 600, interval_s: float = 5
    ) -> float:
        """Return once the server answers; report the log if the container exits first.

        ``at`` is its port, or the path of its socket.
        """
        if isinstance(at, str):
            url = unix_sockets.url_for(name, at)
        else:
            url = f"http://127.0.0.1:{at}/v1"
        started = time.time()
        log = self._follow(name)
        try:
            while True:
                try:
                    seconds = self._ready(url, started, interval_s, min(2.0, interval_s))
                except (TimeoutError, httpx.HTTPError):
                    pass
                else:
                    self.echo(f"{name} is ready after {seconds:.0f} s")
                    return seconds
                running = self._docker("ps", "-q", "--filter", f"name=^{name}$").strip()
                if not running:
                    raise LauncherError(f"{name} exited before it was ready:\n{_why(log.read())}")
                if time.time() - started > timeout_s:
                    raise LauncherError(
                        f"{name} is not ready after {timeout_s:.0f} s and is still starting "
                        f"(a first download can take longer). See: docker logs -f {name}"
                    )
        finally:
            log.close()

    def down(self, names: Sequence[str] | None = None) -> list[str]:
        """Stop this launcher's containers; return their names."""
        stopped = []
        for container in self.containers(names):
            self.echo(f"Stopping {container.name}...")
            self._docker("stop", container.name)
            for _ in range(60):  # --rm removes it shortly after it stops
                if not self._exists(container.name):
                    break
                time.sleep(1)
            stopped.append(container.name)
        return stopped

    def status(self) -> list[str]:
        running = self.containers()
        if not running:
            return ["No model containers are running."]
        rows = [("model", "role", "serves", "address", "state", "GPU memory")]
        for c in running:
            address = "Unix socket" if c.socket else c.ports.split("->")[0] or "-"
            state = c.state
            if state == "running":
                state = "ready" if self.state(c) == "running" else "loading"
            memory = gpu_memory_mib(c.name)
            gpu = f"{memory} MiB" if memory else "-"
            rows.append((c.model_name, c.role, c.model, address, state, gpu))
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        return [
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
            for row in rows
        ]
