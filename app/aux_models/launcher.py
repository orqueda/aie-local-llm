"""Start, watch and stop the model containers.

Every container started here carries labels, ``aie-local-llm.name`` among them, with the memory it
was planned with. A server either publishes its port on 127.0.0.1 only, or has no network at all and
listens on a Unix socket in a directory of its own.

``fetch`` pulls and downloads what a model needs, and is the only step that does. A start takes what
is on this machine: no image is pulled, the server runs with access to Hugging Face turned off and
is not given ``HF_TOKEN``. Before a start the launcher checks that the model fits, and only one
model loads at a time.
"""

from __future__ import annotations

import dataclasses
import getpass
import hashlib
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from app.aux_models.config import Server, flag_args
from app.aux_models.hub import Hub, HubError, HuggingFaceHub, Repo
from app.aux_models.memory import Account, HostMemory, Need, Row, container_usage, read_memory
from app.aux_models.queue import Queue, Ticket
from app.core import unix_sockets
from app.core.catalogue import CacheFile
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


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def _size(bytes_: int) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if bytes_ >= scale:
            return f"{bytes_ / scale:.1f} {unit}"
    return f"{bytes_} bytes"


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
        started_by: str | None = None,
        socket_dir: str = "~/.cache/aie-local-llm-sockets",
        hub: Hub | None = None,
        disk_free: Callable[[Path], int] = free_bytes,
    ) -> None:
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
        self.started_by = started_by
        self.hub = hub or HuggingFaceHub(self.hf_cache / "hub")
        self._disk_free = disk_free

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

    def _as_user(self) -> list[str]:
        """Options for a container that writes to the host's caches as the calling user."""
        return [
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-e",
            "HF_HOME=/hf-cache",
            "-v",
            f"{self.hf_cache}:/hf-cache",
        ]

    def template_name(self, server: Server) -> str:
        model = server.model.replace("/", "--")
        return f"reranker_chat_template.{model}.{server.revision or 'main'}.jinja"

    def _repo_dir(self, model: str) -> Path:
        return self.hf_cache / "hub" / f"models--{model.replace('/', '--')}"

    def _snapshot(self, model: str, revision: str) -> Path:
        return self._repo_dir(model) / "snapshots" / revision

    def _draft_dir(self, server: Server, revision: str) -> Path:
        return self._snapshot(server.model, revision) / "dflash2"

    def _cached_revision(self, server: Server) -> str | None:
        if server.revision:
            return server.revision
        ref = self._repo_dir(server.model) / "refs/main"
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

    def _fetch_command(self, server: Server) -> str:
        args = server.fetch_args or (server.name,)
        return shlex.join(["uv", "run", "python", "-m", "app.aux_models", "fetch", *args])

    def _gguf_path(self, server: Server) -> Path:
        found = sorted(self._repo_dir(server.model).glob(f"snapshots/*/{server.gguf}"))
        if not found:
            raise LauncherError(
                f"{server.gguf} from {server.model} is not in the Hugging Face cache; fetch it "
                f"first:\n  {self._fetch_command(server)}"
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
        head += ["--gpus", "all", "--pull", "never"]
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
        options = [
            *head,
            "--ipc=host",
            *publish,
            "-e",
            f"USER={getpass.getuser()}",
            *[arg for key, value in server.env.items() for arg in ("-e", f"{key}={value}")],
            "-e",
            "HF_HUB_OFFLINE=1",
            *self._as_user(),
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

    def _image_present(self, image: str) -> bool:
        return self._run(["docker", "image", "inspect", image], show=False).returncode == 0

    def _template_made(self, server: Server) -> bool:
        target = self.template_dir / self.template_name(server)
        return target.is_file() and target.stat().st_size > 0

    def _make_template(self, server: Server) -> None:
        """Write the model's chat template from its tokenizer, which is in the cache."""
        name = self.template_name(server)
        self.template_dir.mkdir(parents=True, exist_ok=True)
        self.echo(f"Generating the chat template for {server.model}...")
        self._docker(
            "run",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "-e",
            "HF_HUB_OFFLINE=1",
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

    def _file_present(self, wanted: CacheFile) -> bool:
        target = self.cache_dir / wanted.path if self.cache_dir else None
        return bool(
            target
            and target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == wanted.sha256
        )

    def _fetch_files(self, server: Server) -> None:
        for wanted in server.files:
            if not self.cache_dir:
                raise LauncherError(f"{server.name} needs a cache_dir for {wanted.path}")
            if self._file_present(wanted):
                continue
            target = self.cache_dir / wanted.path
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
        if not revision or not self._complete(self._snapshot(server.model, revision)):
            return False
        return server.base is None or self._complete(self._snapshot(*server.base))

    def missing(self, server: Server) -> str | None:
        """What a start lacks on this machine; ``None`` if nothing."""
        if not self._image_present(server.image):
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
        if not all(self._file_present(wanted) for wanted in server.files):
            return "a file it needs is not in the cache"
        if server.chat_template and not self._template_made(server):
            return "its chat template has not been generated"
        return None

    def _refuse_if_missing(self, servers: Sequence[Server]) -> None:
        lacking = [(s, reason) for s in servers if (reason := self.missing(s))]
        if lacking:
            raise LauncherError(
                "not started; a start downloads nothing.\n"
                + "\n".join(f"  {s.name}: {reason}" for s, reason in lacking)
                + "\nFetch what is missing:\n"
                + "\n".join(f"  {self._fetch_command(s)}" for s, _ in lacking)
            )

    # ------------------------------------------------------------------------------------------
    # Fetching what a start needs
    # ------------------------------------------------------------------------------------------

    def _repos(self, server: Server) -> list[Repo]:
        if server.gguf:
            return [Repo(server.model, server.revision, only=(server.gguf,))]
        repos = [Repo(server.model, server.revision, skip=server.skip_files)]
        if server.base:
            repos.append(Repo(*server.base))
        return repos

    def _adapter_base(self, server: Server) -> Repo | None:
        """The model an adapter was trained on, where no entry pins it."""
        revision = self._cached_revision(server)
        if server.base or server.gguf or not revision:
            return None
        config = self._snapshot(server.model, revision) / "adapter_config.json"
        if not config.is_file():
            return None
        settings = json.loads(config.read_text())
        name = settings.get("base_model_name_or_path")
        return Repo(str(name), settings.get("revision")) if name else None

    def _plan(self, server: Server, sizes: dict[Repo, int]) -> list[str]:
        """What ``fetch`` would do for this server, filling in the size of each download."""

        def row(kind: str, what: str, state: str) -> str:
            return f"  {kind:8}  {what}  {state}"

        lines = [f"{server.name}: {server.description}"]
        image = server.image.split("@")[0]
        lines.append(
            row("image", image, "present" if self._image_present(server.image) else "to pull")
        )
        for repo in self._repos(server):
            if repo not in sizes:
                sizes[repo] = self.hub.to_download(repo)
            what = repo.name + (f" @ {repo.revision[:8]}" if repo.revision else "")
            state = f"{_size(sizes[repo])} to download" if sizes[repo] else "present"
            lines.append(row("weights", what, state))
        for wanted in server.files:
            state = "present" if self._file_present(wanted) else "to download"
            lines.append(row("file", wanted.path, state))
        if server.chat_template:
            made = server.revision and self._template_made(server)
            lines.append(row("template", "chat", "present" if made else "to generate"))
        return lines

    def _fetch_server(self, server: Server) -> None:
        if not self._image_present(server.image):
            self.echo(f"Pulling {server.image}...")
            self._docker("pull", server.image, show=True)
        for repo in self._repos(server):
            self.hub.download(repo)
        if base := self._adapter_base(server):
            self.hub.download(base)
        if server.draft_tokens and not self._draft_cached(server):
            raise LauncherError(
                f"{server.model} has no draft model; set NEMOTRON_PARSE_DRAFT_TOKENS=0"
            )
        self._fetch_files(server)
        # Without a revision the repository can move, so the template is made again.
        if server.chat_template and not (server.revision and self._template_made(server)):
            self._make_template(server)
        if reason := self.missing(server):
            raise LauncherError(f"{server.name}: {reason}, even after fetching it")

    def _unpinned(
        self, servers: Sequence[Server], pinned: Mapping[str, set[str | None]]
    ) -> list[str]:
        """Cached revisions of these servers' models that no entry asks for."""
        lines = []
        asked = [r for s in servers for r in self._repos(s)]
        for repo in sorted({r.name for r in asked}):
            listed = pinned.get(repo)
            if not listed:  # not a listed model
                continue
            wanted = listed | {r.revision for r in asked if r.name == repo}
            if None in wanted:  # something follows the default branch
                continue
            found = self._repo_dir(repo).glob("snapshots/*")
            old = sorted(path.name for path in found if path.name not in wanted)
            if old:
                lines.append(
                    f"{repo} also has revisions that no entry pins. To remove them:\n  "
                    + shlex.join(["uv", "run", "hf", "cache", "rm", *old])
                )
        return lines

    def fetch(
        self,
        servers: Sequence[Server],
        *,
        pinned: Mapping[str, set[str | None]] | None = None,
        dry_run: bool = False,
    ) -> None:
        """Pull and download what these servers need to start. Nothing is started or removed.

        ``pinned`` gives each repository's revisions in the catalogue, to report the others.
        With ``dry_run``, only say what would be fetched.
        """
        self.hf_cache.mkdir(parents=True, exist_ok=True)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)  # or Docker creates it as root
        try:
            sizes: dict[Repo, int] = {}
            for server in servers:
                for line in self._plan(server, sizes):
                    self.echo(line)
            total, free = sum(sizes.values()), self._disk_free(self.hf_cache)
            self.echo(
                f"Model files to download: {_size(total)}; free on disk: {_size(free)}. "
                "Images are not counted."
            )
            if dry_run:
                return
            if total > free:
                raise LauncherError(f"not enough disk space for {_size(total)} of model files")
            for server in servers:
                self._fetch_server(server)
                self.echo(f"{server.name} is ready to start")
        except HubError as exc:
            raise LauncherError(str(exc)) from exc
        for line in self._unpinned(servers, pinned or {}):
            self.echo(line)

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
        self._refuse_if_missing(servers)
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
                if self.cache_dir:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)  # or Docker makes it as root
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
                        f"{name} is not ready after {timeout_s:.0f} s and is still starting. "
                        f"See: docker logs -f {name}"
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
