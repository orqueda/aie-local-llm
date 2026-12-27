"""Start, watch and stop the hosted model containers.

Every container started here carries the label ``aie-local-llm.aux``; ``down`` stops only those.
Ports are published on 127.0.0.1 only, and ``HF_TOKEN`` is passed by name.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import socket
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.aux_models.config import Server, flag_args
from app.core.config import REPO_ROOT
from bench.aux_identity import gpu_memory_mib
from bench.serve_bench import wait_ready

LABEL = "aie-local-llm.aux"
PROFILE_LABEL = "aie-local-llm.profile"
MODEL_LABEL = "aie-local-llm.model"
# The benchmark reads the served template from here.
TEMPLATE_DIR = REPO_ROOT / "docker/nemotron-rerank/.generated"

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


def memory_gib() -> tuple[float, float]:
    """Available and total host memory, which the GPU shares on unified-memory machines."""
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available, total = (int(fields[k].split()[0]) / 2**20 for k in ("MemAvailable", "MemTotal"))
    return available, total


def fetch(url: str) -> bytes:
    response = httpx.get(url, timeout=120, follow_redirects=True)
    response.raise_for_status()
    return response.content


def port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


@dataclass
class Container:
    name: str
    service: str
    profile: str
    model: str
    state: str
    ports: str


class Launcher:
    def __init__(
        self,
        cache_dir: str | None = None,
        *,
        run: Run = run_command,
        home: Path | None = None,
        template_dir: Path = TEMPLATE_DIR,
        in_use: Callable[[int], bool] = port_in_use,
        ready: Callable[..., float] = wait_ready,
        echo: Callable[[str], None] = print,
        memory: Callable[[], tuple[float, float]] = memory_gib,
        download: Callable[[str], bytes] = fetch,
    ) -> None:
        self.home = home or Path.home()
        self.cache_dir = self._expand(cache_dir) if cache_dir else None
        self.hf_cache = self.home / ".cache/huggingface"
        self.template_dir = template_dir
        self._run = run
        self._in_use = in_use
        self._ready = ready
        self.echo = echo
        self._memory = memory
        self._fetch = download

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
            "-e",
            "HF_TOKEN",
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

    def command(self, server: Server) -> list[str]:
        """The ``docker run`` arguments for this server."""
        mounts: list[str] = []
        if self.cache_dir:
            mounts += ["-v", f"{self.cache_dir}:/tmp/.cache"]
        if server.chat_template:
            mounts += ["-v", f"{self.template_dir}:/templates:ro"]

        flags = ["--served-model-name", server.model]
        flags += ["--max-model-len", server.max_model_len]
        flags += ["--gpu-memory-utilization", server.gpu_memory_utilization]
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

        return [
            "run",
            "-d",
            "--rm",
            "--name",
            server.container,
            "--label",
            f"{LABEL}={server.service}",
            "--label",
            f"{PROFILE_LABEL}={server.profile}",
            "--label",
            f"{MODEL_LABEL}={server.model}",
            "--gpus",
            "all",
            "--ipc=host",
            "-p",
            f"127.0.0.1:{server.port}:8000",
            "-e",
            f"USER={getpass.getuser()}",
            *[arg for key, value in server.env.items() for arg in ("-e", f"{key}={value}")],
            *(["-e", "HF_HUB_OFFLINE=1"] if server.skip_files else []),
            *self._as_user(),
            *mounts,
            server.image,
            server.model,
            *flags,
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
        self._docker(
            "run",
            "--rm",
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
                raise LauncherError(f"{server.service} needs a cache_dir for {wanted.path}")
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

    def _check_memory(self, server: Server) -> None:
        """Refuse a service that runs alone while something else holds the memory it needs."""
        available, total = self._memory()
        needed = float(server.gpu_memory_utilization) * total
        if available >= needed:
            return
        running = self._docker("ps", "--filter", "name=aie-local-llm", "--format", "{{.Names}}")
        holders = []
        for name in running.split():
            memory = gpu_memory_mib(name)
            holders.append(f"{name} ({memory} MiB)" if memory else name)
        advice = (
            f"Stop these first (bash docker/stop.sh): {', '.join(holders)}"
            if holders
            else "No container of this project is running; see nvidia-smi and free -g."
        )
        raise LauncherError(
            f"{server.service} runs alone and needs {needed:.0f} GiB free "
            f"({server.gpu_memory_utilization} of {total:.0f} GiB); "
            f"{available:.0f} GiB are available.\n{advice}"
        )

    # ------------------------------------------------------------------------------------------
    # up, wait, down, status
    # ------------------------------------------------------------------------------------------

    def _exists(self, name: str) -> bool:
        return bool(self._docker("ps", "-aq", "--filter", f"name=^{name}$").strip())

    def up(self, server: Server) -> None:
        if self._exists(server.container):
            raise LauncherError(
                f"{server.container} already exists; stop it first (down, or bash docker/stop.sh)"
            )
        if self._in_use(server.port):
            raise LauncherError(
                f"port {server.port} is in use; stop what holds it (status) or pass --port"
            )
        if server.exclusive:
            self._check_memory(server)
        self.echo(f"{server.service} [{server.profile}]: {server.description}")
        self.hf_cache.mkdir(parents=True, exist_ok=True)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)  # or Docker creates it as root
        self._pull_if_missing(server.image)
        if server.chat_template:
            self._prepare_template(server)
        if server.draft_tokens:
            self._prepare_draft(server)
        self._prepare_files(server)
        self._prepare_model(server)
        self._docker(*self.command(server))

        published = self._docker("port", server.container).split()
        hosts = [p for p in published if ":" in p]
        if not hosts or any(not p.startswith("127.0.0.1:") for p in hosts):
            self._docker("stop", server.container)
            raise LauncherError(f"stopped {server.container}: published beyond loopback: {hosts}")
        self.echo(f"Started {server.container} on 127.0.0.1:{server.port} ({server.model})")

    def wait(self, name: str, port: int, timeout_s: float = 600, interval_s: float = 5) -> float:
        """Return once the server answers; report the log if the container exits first."""
        started = time.time()
        log = ""
        while True:
            try:
                seconds = self._ready(
                    f"http://127.0.0.1:{port}/v1", started, interval_s, min(2.0, interval_s)
                )
            except (TimeoutError, httpx.HTTPError):
                pass
            else:
                self.echo(f"{name} is ready after {seconds:.0f} s")
                return seconds
            # --rm removes a failed container with its log, so keep the last lines seen.
            proc = self._run(["docker", "logs", "--tail", "400", name], show=False)
            if proc.returncode == 0:
                log = (proc.stdout or "") + (proc.stderr or "")
            running = self._docker("ps", "-q", "--filter", f"name=^{name}$").strip()
            if not running:
                errors = [line for line in log.splitlines() if "Error" in line]
                raise LauncherError(
                    f"{name} exited before it was ready:\n" + "\n".join(errors[-5:])
                )
            if time.time() - started > timeout_s:
                raise LauncherError(
                    f"{name} is not ready after {timeout_s:.0f} s and is still starting "
                    f"(a first download can take longer). See: docker logs -f {name}"
                )

    def containers(self, service: str | None = None, profile: str | None = None) -> list[Container]:
        """Containers started by this launcher."""
        label = f"label={LABEL}={service}" if service else f"label={LABEL}"
        filters = ["--filter", label]
        if profile:
            filters += ["--filter", f"label={PROFILE_LABEL}={profile}"]
        fields = [
            "{{.Names}}",
            f'{{{{.Label "{LABEL}"}}}}',
            f'{{{{.Label "{PROFILE_LABEL}"}}}}',
            f'{{{{.Label "{MODEL_LABEL}"}}}}',
            "{{.State}}",
            "{{.Ports}}",
        ]
        out = self._docker("ps", "-a", *filters, "--format", "\t".join(fields))
        return [Container(*line.split("\t")) for line in out.splitlines() if line]

    def down(self, service: str | None = None, profile: str | None = None) -> list[str]:
        """Stop this launcher's containers; return their names."""
        stopped = []
        for container in self.containers(service, profile):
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
            return ["No auxiliary or exclusive model containers are running."]
        rows = [("container", "profile", "model", "address", "state", "GPU memory")]
        for c in running:
            address = c.ports.split("->")[0] or "-"
            state = c.state
            if state == "running":
                state = "ready" if self._healthy(address) else "starting"
            memory = gpu_memory_mib(c.name)
            rows.append(
                (c.name, c.profile, c.model, address, state, f"{memory} MiB" if memory else "-")
            )
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        return [
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
            for row in rows
        ]

    def _healthy(self, address: str) -> bool:
        try:
            return httpx.get(f"http://{address}/health", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False
