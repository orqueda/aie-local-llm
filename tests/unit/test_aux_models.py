"""The model launcher, run against a stand-in ``docker``: no GPU, container or network."""

import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.aux_models.__main__ import main
from app.aux_models.compose import SIDECAR_LABEL
from app.aux_models.config import Options, Server, flag_args, resolve
from app.aux_models.hub import HubError, Repo
from app.aux_models.launcher import (
    GPU_LABEL,
    HOST_LABEL,
    MODEL_LABEL,
    NAME_LABEL,
    PORT_LABEL,
    ROLE_LABEL,
    RUNTIME_LABEL,
    SOCKET_LABEL,
    STARTED_LABEL,
    FollowedLog,
    Launcher,
    LauncherError,
)
from app.aux_models.memory import HostMemory
from app.core.catalogue import CacheFile, Catalogue, get_catalogue

REPO = Path(__file__).parents[2]
CATALOGUE = get_catalogue()
TOTAL = 121.69
QWEN_REVISION = CATALOGUE.models["qwen3.5-9b"].revision
assert QWEN_REVISION
PARSE_REVISION = CATALOGUE.models["parse"].revision
assert PARSE_REVISION
EMBED = "aie-local-llm-embed-8b"
ON_A_PORT = Options(tcp=True)
"""For a vLLM model, which otherwise listens on a Unix socket."""


def server(name: str, **kwargs: Any) -> Server:
    return resolve(CATALOGUE, name, **kwargs)


def wrapper(name: str, prefix: str, **env: str) -> Server:
    """What a ``run.sh`` asks for: a default model and its variables."""
    variables = {prefix + key: value for key, value in env.items()}
    return resolve(CATALOGUE, name, env=variables, env_prefix=prefix, named=False)


@dataclasses.dataclass
class FakeContainer:
    labels: dict[str, str] = dataclasses.field(default_factory=dict)
    network: str = "bridge"
    ports: list[str] = dataclasses.field(default_factory=list)
    state: str = "running"


class FakeDocker:
    """Keeps a list of containers and answers the few subcommands the launcher uses."""

    def __init__(self, home: Path, templates: Path) -> None:
        self.home = home
        self.templates = templates
        self.sockets = home / "sockets"
        """The fixture makes it a short path, as a socket's has to be."""
        self.calls: list[list[str]] = []
        self.containers: dict[str, FakeContainer] = {}
        self.started: list[dict[str, Any]] = []
        """The Compose files that were run."""
        self.images_present = True
        self.pulled: set[str] = set()
        self.hub = FakeHub(home)
        self.publish = ""
        """Set to publish elsewhere than the file says."""
        self.network = "none"
        """What docker says the network of a container started without one is."""
        self.sidecar_state = "running"
        self.compose_error = ""
        self.exit_on_logs = False
        self.log = "INFO starting\n"
        self.followed: list[str] = []

    def __call__(
        self, args: Sequence[str], *, show: bool = False
    ) -> subprocess.CompletedProcess[str]:
        assert args[0] == "docker"
        call = list(args[1:])
        self.calls.append(call)
        code, out, error = 0, "", ""
        if call[:2] == ["image", "inspect"]:
            code = 0 if self.images_present or call[2] in self.pulled else 1
        elif call[0] == "pull":
            self.pulled.add(call[1])
        elif call[0] == "compose":
            code, error = self._compose(Path(call[call.index("-f") + 1]))
        elif call[0] == "ps":
            out = self._ps(call)
        elif call[0] == "run":
            (self.templates / call[-1].removeprefix("/out/")).write_text("template")
        elif call[0] == "inspect":
            template, name = call[2], call[3]
            container = self.containers[name]
            out = f"id-{name}\n" if template == "{{.Id}}" else f"{container.network}\n"
        elif call[0] == "port":
            out = "".join(
                f"{inside}/tcp -> {self.publish or host}:{port}\n"
                for host, port, inside in (p.split(":") for p in self.containers[call[1]].ports)
            )
        elif call[0] == "stop":
            self.containers[call[1]].state = "exited"
        elif call[0] == "rm":
            del self.containers[call[-1]]
        return subprocess.CompletedProcess(list(args), code, out, error)

    def _compose(self, path: Path) -> tuple[int, str]:
        """``up``: one container for each service of the file."""
        document = yaml.safe_load(path.read_text())
        self.started.append(document)
        for service in document["services"].values():
            network = service["network_mode"]
            if network == "none":
                network = self.network
            state = "running"
            if network.startswith("service:"):
                server = document["services"][network.removeprefix("service:")]
                network = f"container:id-{server['container_name']}"
                state = self.sidecar_state
            self.containers[service["container_name"]] = FakeContainer(
                dict(service["labels"]), network, service.get("ports", []), state
            )
        return (1, "progress\n" * 200 + self.compose_error) if self.compose_error else (0, "")

    def _ps(self, call: list[str]) -> str:
        wanted = call[call.index("--filter") + 1]
        if wanted.startswith("name="):
            name = wanted.removeprefix("name=^").removesuffix("$")
            container = self.containers.get(name)
            if "-q" in call:
                return f"id-{name}\n" if container and container.state == "running" else ""
            return f"{container.state}\n" if container else ""
        if wanted == f"label={SIDECAR_LABEL}":
            return "".join(
                f"{n}\t{c.state}\t{c.labels[SIDECAR_LABEL]}\n"
                for n, c in self.containers.items()
                if SIDECAR_LABEL in c.labels
            )
        return "".join(
            self._row(n, c) for n, c in self.containers.items() if NAME_LABEL in c.labels
        )

    def follow(self, name: str) -> "FakeLog":
        self.followed.append(name)
        return FakeLog(self)

    @staticmethod
    def _row(name: str, container: FakeContainer) -> str:
        labels = container.labels
        keys = (NAME_LABEL, MODEL_LABEL, ROLE_LABEL, PORT_LABEL, GPU_LABEL, HOST_LABEL)
        port = labels[PORT_LABEL]
        ports = f"127.0.0.1:{port}->8000/tcp" if port else ""
        later = [labels.get(k, "") for k in (STARTED_LABEL, RUNTIME_LABEL, SOCKET_LABEL)]
        row = [name, *[labels[k] for k in keys], container.state, ports, *later]
        return "\t".join(row) + "\n"


class FakeHub:
    """Stands in for the Hub: a download writes the files of a complete repository."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.sizes: dict[str, int] = {}
        """Bytes each repository still has to download."""
        self.downloads: list[Repo] = []
        self.has_draft = True
        self.complete = True
        self.error = ""

    def to_download(self, repo: Repo) -> int:
        if self.error:
            raise HubError(self.error)
        return self.sizes.get(repo.name, 0)

    def download(self, repo: Repo) -> None:
        self.downloads.append(repo)
        folder, revision = repo.name.replace("/", "--"), repo.revision or "fetched"
        if repo.only:
            cache_gguf(self.home, repo.only[0], folder, revision)
        else:
            missing = "" if self.complete else "model-2.safetensors"
            cache_model(self.home, folder, revision, missing=missing)
            if repo.name.endswith("Parse") and self.has_draft:
                cache_draft(self.home, revision)
        if repo.revision is None:
            refs = self.home / f".cache/huggingface/hub/models--{folder}/refs"
            refs.mkdir(exist_ok=True)
            (refs / "main").write_text(revision)


class FakeLog:
    """The followed log of a ``FakeDocker``'s container, which may exit while being followed."""

    def __init__(self, docker: FakeDocker) -> None:
        self.docker = docker
        if docker.exit_on_logs:  # the servers, not their sidecars
            for container in docker.containers.values():
                if NAME_LABEL in container.labels:
                    container.state = "exited"

    def read(self) -> str:
        return self.docker.log

    def close(self) -> None:
        pass


def cache_draft(home: Path, revision: str, model: str = "nvidia--Nemotron-3.5-Parse") -> None:
    draft = home / f".cache/huggingface/hub/models--{model}/snapshots/{revision}/dflash2"
    draft.mkdir(parents=True, exist_ok=True)
    (draft / "model.safetensors").touch()


def cache_model(home: Path, repo: str, revision: str, *, missing: str = "") -> None:
    snapshot = home / f".cache/huggingface/hub/models--{repo}/snapshots/{revision}"
    snapshot.mkdir(parents=True, exist_ok=True)
    shards = ["model-1.safetensors", "model-2.safetensors"]
    index = {"weight_map": dict(zip("ab", shards, strict=True))}
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index))
    for name in [*shards, "config.json", "tokenizer.json", "tokenizer_config.json"]:
        if name != missing:
            (snapshot / name).touch()


def cache_gguf(
    home: Path,
    name: str = "Qwen3.8-27B-Q8_0.gguf",
    repo: str = "ggml-org--Qwen3.8-27B-GGUF",
    revision: str = "abc",
) -> None:
    snapshot = home / f".cache/huggingface/hub/models--{repo}/snapshots/{revision}"
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / name).touch()


def fetch_everything(docker: FakeDocker) -> None:
    """Put on the fake machine what every entry needs to start."""
    launcher = make_launcher(docker)
    for name in CATALOGUE.models:
        wanted = server(name)
        for repo in launcher._repos(wanted):
            docker.hub.download(repo)
        if wanted.chat_template:
            (docker.templates / launcher.template_name(wanted)).write_text("template")
    docker.hub.downloads.clear()
    vocabulary = docker.home / ".cache/aux/tiktoken/vocab"
    vocabulary.parent.mkdir(parents=True)
    vocabulary.write_bytes(b"vocabulary")


@pytest.fixture
def bare(tmp_path: Path) -> Iterator[FakeDocker]:
    """A machine with no image and no model."""
    (tmp_path / "templates").mkdir()
    fake = FakeDocker(tmp_path / "home", tmp_path / "templates")
    fake.images_present = False
    with tempfile.TemporaryDirectory(prefix="aie-", dir="/tmp") as sockets:
        fake.sockets = Path(sockets) / "sockets"
        yield fake


@pytest.fixture
def docker(bare: FakeDocker) -> FakeDocker:
    """A machine where everything has been fetched."""
    bare.images_present = True
    fetch_everything(bare)
    return bare


def make_launcher(docker: FakeDocker, **kwargs: Any) -> Launcher:
    defaults: dict[str, Any] = {
        "run": docker,
        "home": docker.home,
        "template_dir": docker.templates,
        "in_use": lambda port: False,
        "ready": lambda *a: 12.0,
        "echo": lambda text: None,
        "memory": lambda: HostMemory(115.0, TOTAL),
        "usage": lambda name: (None, None),
        "alive": lambda port: True,
        "sleep": lambda seconds: None,
        "download": lambda url: b"vocabulary",
        "follow": docker.follow,
        "socket_dir": str(docker.sockets),
        "hub": docker.hub,
        "disk_free": lambda path: 10**12,
    }
    return Launcher("~/.cache/aux", **{**defaults, **kwargs})


def flag(call: list[str], name: str) -> str:
    return call[call.index(name) + 1]


def service(launcher: Launcher, wanted: Server, name: str = "server") -> dict[str, Any]:
    """One container of the server's Compose file."""
    found: dict[str, Any] = yaml.safe_load(launcher.render(wanted))["services"][name]
    return found


def forget(docker: FakeDocker, model: str) -> None:
    """Remove a repository from the fake cache."""
    repo = f"models--{model.replace('/', '--')}"
    shutil.rmtree(docker.home / ".cache/huggingface/hub" / repo)


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


def test_images_and_checkpoints_are_pinned() -> None:
    for name, entry in CATALOGUE.models.items():
        assert "@sha256:" in str(entry.image)
        if entry.role != "chat":
            assert re.fullmatch("[0-9a-f]{40}", entry.revision or ""), name


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"image": "vllm:latest"}, "pinned by digest"),
        ({"port": 8000}, "share port 8000"),
        ({"memory": None}, "missing: memory"),
        ({"base_url": "http://127.0.0.1:9/v1"}, "leave out the runtime"),
        ({"extends": "none"}, "unknown template"),
    ],
)
def test_bad_config_is_rejected(change: dict[str, Any], message: str) -> None:
    data = CATALOGUE.model_dump()
    data["models"]["embed-8b"] |= change
    with pytest.raises(ValueError, match=message):
        Catalogue.model_validate(data)


def test_entry_settings_replace_the_template_and_flags_are_merged() -> None:
    long = CATALOGUE.models["qwen3.8-27b-long"]
    assert long.max_model_len == 262144 and CATALOGUE.models["qwen3.8-27b"].max_model_len == 32768
    # The smaller entry has too little memory for vLLM's default of 256 sequences.
    assert server("qwen3.8-27b").max_num_seqs == 128 and long.max_num_seqs is None
    assert long.flags["--dtype"] == "bfloat16" and long.flags["--reasoning-parser"] == "qwen3"


def test_a_server_run_elsewhere_is_not_started() -> None:
    data = CATALOGUE.model_dump()
    data["models"] = {
        "remote": {
            "description": "Elsewhere.",
            "role": "chat",
            "kind": "chat",
            "model": "org/model",
            "base_url": "http://192.0.2.1:8000/v1",
        }
    }
    data["aliases"] = {}
    with pytest.raises(ValueError, match="run elsewhere"):
        resolve(Catalogue.model_validate(data), "remote")


def test_decision_model_command_pins_its_revision_and_memory(docker: FakeDocker) -> None:
    found = service(make_launcher(docker), server("kev-4b", options=ON_A_PORT))
    command = found["command"]
    assert found["ports"] == ["127.0.0.1:8003:30000"]
    assert flag(command, "--revision") == CATALOGUE.models["kev-4b"].revision
    assert float(flag(command, "--mem-fraction-static")) == pytest.approx(
        11 / (115 - 3.6), abs=1e-4
    )
    assert flag(command, "--context-length") == "16384"
    assert "--enable-metrics" in command
    # The chat template's flags do not apply.
    assert "--dtype" not in command and found["environment"]["HF_HUB_OFFLINE"] == "1"


def test_flag_values_are_rendered_and_ranges_expanded() -> None:
    args = flag_args(
        {"--a": {"x": True}, "--b": [1, "4..12..4"], "--c": True, "--d": None, "--e": 0.5}
    )
    assert args == ["--a", '{"x":true}', "--b", "1", "4", "8", "12", "--c", "--e", "0.5"]


def test_listed_model_variable_selects_its_entry() -> None:
    chosen = wrapper("embed-8b", "NEMOTRON_EMBED_", MODEL="nvidia/Nemotron-3.5-Embed-8B-NVFP4")
    assert (chosen.name, chosen.port) == ("embed-8b-nvfp4", 8013)
    assert chosen.flags["--runner"] == "pooling"
    assert chosen.revision == CATALOGUE.models["embed-8b-nvfp4"].revision


def test_unlisted_model_takes_no_entry_flags_or_revision() -> None:
    with pytest.raises(ValueError, match="--memory GIB or NEMOTRON_EMBED_GPU"):
        wrapper("embed-8b", "NEMOTRON_EMBED_", MODEL="org/Other_Model")
    other = wrapper(
        "embed-8b", "NEMOTRON_EMBED_", MODEL="org/Other_Model", GPU_MEMORY_UTILIZATION="0.2"
    )
    assert (other.name, other.model, other.revision) == ("other_model", "org/Other_Model", None)
    assert other.flags == CATALOGUE.templates["embed"]["flags"]
    assert (other.port, other.gpu_memory_utilization, other.gpu_gib) == (8010, "0.2", None)


def test_model_option_needs_its_memory() -> None:
    with pytest.raises(ValueError, match="--memory GIB"):
        server("qwen3.5-9b", options=Options(model="org/other"))
    other = server("qwen3.5-9b", options=Options(model="org/other", memory_gib=30))
    assert other.gpu_gib == 30 and "--reasoning-parser" not in other.flags


def test_revision_variable_applies_to_a_wrapper() -> None:
    assert wrapper("embed-8b", "NEMOTRON_EMBED_", REVISION="abc").revision == "abc"


def test_a_named_model_ignores_the_model_variables() -> None:
    env = {"NEMOTRON_PARSE_MODEL": "org/other", "NEMOTRON_PARSE_REVISION": "abc"}
    chosen = server("parse", env=env)
    assert chosen.model == "nvidia/Nemotron-3.5-Parse" and chosen.revision == PARSE_REVISION
    assert chosen.ignored == ("NEMOTRON_PARSE_MODEL", "NEMOTRON_PARSE_REVISION")


def test_environment_overrides_and_options_win() -> None:
    env = {
        "NEMOTRON_PARSE_IMAGE": "vllm:test",
        "NEMOTRON_PARSE_PORT": "9012",
        "NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION": "0.05",
        "NEMOTRON_PARSE_MAX_MODEL_LEN": "4096",
        "NEMOTRON_PARSE_DRAFT_TOKENS": "8",
        "NEMOTRON_PARSE_EXTRA_ARGS": '--seed 1 --limit {"image":2}',
    }
    chosen = server("parse", env=env)
    assert (chosen.image, chosen.port, chosen.draft_tokens) == ("vllm:test", 9012, 8)
    assert (chosen.gpu_memory_utilization, chosen.max_model_len) == ("0.05", 4096)
    assert chosen.extra_args == ["--seed", "1", "--limit", '{"image":2}']
    named = server("parse", env=env, options=Options(port=7000, memory_gib=6, max_model_len=64))
    assert (named.port, named.gpu_gib, named.max_model_len) == (7000, 6, 64)
    assert named.gpu_memory_utilization is None


@pytest.mark.parametrize("value", ["33", "-1", "many"])
def test_invalid_draft_length(value: str) -> None:
    with pytest.raises(ValueError, match="from 0 to 32"):
        server("parse", env={"NEMOTRON_PARSE_DRAFT_TOKENS": value})


def test_warns_when_the_memory_figures_do_not_cover_the_request() -> None:
    longer = server("qwen3.5-9b", options=Options(max_model_len=65536))
    assert "not 65536" in longer.warnings[0]
    small = server("gemma-4-26b", options=Options(memory_gib=20))
    assert "below 25 GiB" in small.warnings[0]
    assert not server("gemma-4-26b").warnings


def test_memory_becomes_a_fraction_of_this_machine(docker: FakeDocker) -> None:
    sized = make_launcher(docker).sized(server("qwen3.5-9b"))
    assert sized.gpu_memory_utilization == "0.2877"  # 35 of 121.69, rounded up
    # The parser has not started below 0.04.
    assert make_launcher(docker).sized(server("parse")).gpu_memory_utilization == "0.0403"
    bigger = make_launcher(docker, memory=lambda: HostMemory(500.0, 512.0, ((95.0, 96.0),)))
    assert bigger.sized(server("qwen3.5-9b")).gpu_memory_utilization == "0.3646"


# --------------------------------------------------------------------------------------------
# The Compose file
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "port"), [("embed-8b", 8010), ("rerank-8b", 8011)])
def test_command_publishes_on_loopback_and_keeps_the_token_out(
    docker: FakeDocker, name: str, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    launcher = make_launcher(docker)
    wanted = server(name, env=os.environ, options=ON_A_PORT)
    text = launcher.render(wanted)
    found = service(launcher, wanted)

    assert found["ports"] == [f"127.0.0.1:{port}:8000"] and found["network_mode"] == "bridge"
    assert "HF_TOKEN" not in text and "hf_secret_value" not in text
    assert found["environment"]["HF_HUB_OFFLINE"] == "1" and found["pull_policy"] == "never"
    assert found["container_name"] == f"aie-local-llm-{name}"
    assert found["user"] == f"{os.getuid()}:{os.getgid()}"
    assert f"{docker.home}/.cache/aux:/tmp/.cache" in found["volumes"]
    # A stopped server keeps its container and its log.
    assert "restart" not in found
    command = found["command"]
    assert flag(command, "--revision") == flag(command, "--tokenizer-revision")


def test_command_labels_the_container_with_its_plan(docker: FakeDocker) -> None:
    found = service(make_launcher(docker), server("embed-1b-nvfp4", options=ON_A_PORT))
    labels, command = found["labels"], found["command"]
    assert labels[RUNTIME_LABEL] == "vllm" and labels[NAME_LABEL] == "embed-1b-nvfp4"
    assert (labels[ROLE_LABEL], labels[GPU_LABEL]) == ("embed", "6")
    assert (labels[HOST_LABEL], labels[PORT_LABEL]) == ("4.5", "8015")
    sizes = command[command.index("--cudagraph-capture-sizes") + 1 :]
    assert sizes[:6] == ["1", "2", "4", "8", "16", "24"] and sizes[-1] == "32768"


@pytest.mark.parametrize("name", ["embed-8b", "rerank-8b"])
def test_text_only_turns_off_images(docker: FakeDocker, name: str) -> None:
    wanted = server(name, options=Options(text_only=True))
    command = service(make_launcher(docker), wanted)["command"]
    assert flag(command, "--limit-mm-per-prompt") == '{"image":0}'
    assert command.count("--limit-mm-per-prompt") == 1 and "--compilation-config" not in command


def test_parser_command_has_the_draft_and_code_revision(docker: FakeDocker) -> None:
    command = service(make_launcher(docker), server("parse"))["command"]
    assert flag(command, "--code-revision") == PARSE_REVISION
    assert json.loads(flag(command, "--speculative-config")) == {
        "method": "dflash",
        "model": "/hf-cache/hub/models--nvidia--Nemotron-3.5-Parse/snapshots/"
        f"{PARSE_REVISION}/dflash2",
        "num_speculative_tokens": 16,
    }
    off = server("parse", env={"NEMOTRON_PARSE_DRAFT_TOKENS": "0"})
    assert "--speculative-config" not in service(make_launcher(docker), off)["command"]


def test_lmcache_command(docker: FakeDocker) -> None:
    lmcache = wrapper("qwen2.5-3b-lmcache", "VLLM_", MAX_MODEL_LEN="2048")
    launcher = make_launcher(docker)
    found = service(launcher, lmcache)
    command = found["command"]
    assert found["network_mode"] == "none" and found["entrypoint"] == ["vllm"]
    assert flag(command, "--uds") == "/run/aie/server.sock"
    assert command[:2] == ["serve", "Qwen/Qwen2.5-3B-Instruct"]
    connector = json.loads(flag(command, "--kv-transfer-config"))
    # Not the in-process connector, which loads back wrong caches with this vLLM.
    assert connector["kv_connector"] == "LMCacheMPConnector" and connector["kv_role"] == "kv_both"
    port = connector["kv_connector_extra_config"]["lmcache.mp.port"]
    cache = service(launcher, lmcache, "cache")["command"]
    assert cache[0] == "server" and flag(cache, "--port") == str(port)
    assert flag(cache, "--l1-size-gb") == "40" and flag(cache, "--chunk-size") == "256"


def test_the_size_of_the_lmcache_cache_can_be_set(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    planned = server("qwen2.5-3b-lmcache").host_gib
    # What is added to the cache is added to the memory the model needs.
    for size, host in (("60", planned + 20), ("8", planned)):
        wanted = server("qwen2.5-3b-lmcache", env={"LMCACHE_MAX_LOCAL_CPU_SIZE": size})
        assert flag(service(launcher, wanted, "cache")["command"], "--l1-size-gb") == size
        assert wanted.host_gib == host
    for size in ("lots", "0", "-1"):
        with pytest.raises(ValueError, match="size in GiB"):
            server("qwen2.5-3b-lmcache", env={"LMCACHE_MAX_LOCAL_CPU_SIZE": size})


def test_a_model_variable_stays_with_its_kind_of_server() -> None:
    # The LMCache script must not turn into a plain vLLM start.
    with pytest.raises(ValueError, match="--memory GIB"):
        wrapper("qwen2.5-3b-lmcache", "VLLM_", MODEL="Qwen/Qwen3.5-9B")


def test_sglang_command(docker: FakeDocker) -> None:
    wanted = server("qwen2.5-3b-sglang", options=ON_A_PORT)
    found = service(make_launcher(docker), wanted)
    command = found["command"]
    assert found["ports"] == ["127.0.0.1:30000:30000"] and flag(command, "--host") == "0.0.0.0"
    assert flag(command, "--model-path") == "Qwen/Qwen2.5-3B-Instruct"
    assert flag(command, "--context-length") == "4096"
    assert float(flag(command, "--mem-fraction-static")) == pytest.approx(
        49 / (115 - 3.6), abs=1e-4
    )
    assert "--gpu-memory-utilization" not in command


@pytest.mark.parametrize(
    "memory, free",
    # Where the GPU shares the host's memory, the server has taken some before it looks.
    [(HostMemory(56.0, TOTAL), 52.4), (HostMemory(100.0, 128.0, ((40.0, 96.0),)), 40.0)],
    ids=["shared", "own"],
)
def test_sglang_takes_its_share_of_what_is_free_as_it_starts(
    docker: FakeDocker, memory: HostMemory, free: float
) -> None:
    seen = [HostMemory(110.0, TOTAL)]
    launcher = make_launcher(docker, memory=lambda: seen[0])
    sized = launcher.sized(server("kev-4b"))
    assert sized.gpu_memory_utilization is None
    seen[0] = memory  # other models loaded while this one was queued
    share = float(flag(service(launcher, sized)["command"], "--mem-fraction-static"))
    assert share * free == pytest.approx(11, abs=0.02)


def test_a_fraction_given_for_sglang_is_of_the_free_memory(docker: FakeDocker) -> None:
    launcher = make_launcher(docker, memory=lambda: HostMemory(50.0, TOTAL))
    given = wrapper("qwen2.5-3b-sglang", "SGLANG_", GPU_MEMORY_UTILIZATION="0.2")
    sized = launcher.sized(given)
    assert sized.gpu_gib == 9.3  # 0.2 of 50 - 3.6
    assert flag(service(launcher, sized)["command"], "--mem-fraction-static") == "0.2"


@pytest.mark.parametrize("available", [14.0, 2.0])
def test_sglang_forced_into_too_little_memory_is_given_all_of_it(
    docker: FakeDocker, available: float
) -> None:
    launcher = make_launcher(docker, memory=lambda: HostMemory(available, TOTAL))
    command = service(launcher, server("kev-4b"))["command"]
    assert flag(command, "--mem-fraction-static") == "1"


def test_llamacpp_command_reads_the_cached_file(docker: FakeDocker) -> None:
    found = service(make_launcher(docker), server("qwen3.8-27b-gguf"))
    command = found["command"]
    socket = socket_of(docker, "qwen3.8-27b-gguf")
    assert found["volumes"] == [
        f"{docker.home}/.cache/huggingface:/hf:ro",
        f"{socket.parent}:/run/aie",
    ]
    assert "HF_TOKEN" not in found["environment"]
    assert flag(command, "--model").startswith("/hf/hub/models--ggml-org--")
    assert flag(command, "--alias") == "ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-Q8_0"
    assert flag(command, "--ctx-size") == "8192" and flag(command, "--flash-attn") == "on"
    assert "--metrics" in command


def test_llamacpp_on_a_socket_has_no_network_and_is_health_checked_there(
    docker: FakeDocker,
) -> None:
    options = Options()
    found = service(make_launcher(docker), server("qwen3.8-27b-gguf", options=options))

    assert found["network_mode"] == "none" and "ports" not in found
    assert found["command"][-2:] == ["--host", "/run/aie/server.sock"]
    assert "--port" not in found["command"] and "0.0.0.0" not in found["command"]
    check = found["healthcheck"]["test"]
    assert check[check.index("--unix-socket") + 1] == "/run/aie/server.sock"
    assert found["labels"][SOCKET_LABEL] == str(socket_of(docker, "qwen3.8-27b-gguf"))
    assert found["labels"][PORT_LABEL] == ""


def test_llamacpp_on_a_port_publishes_it_on_loopback(docker: FakeDocker) -> None:
    wanted = server("qwen3.8-27b-gguf", options=Options(tcp=True))
    found = service(make_launcher(docker), wanted)

    assert found["ports"] == ["127.0.0.1:8002:8080"] and found["network_mode"] == "bridge"
    assert (
        flag(found["command"], "--host") == "0.0.0.0" and flag(found["command"], "--port") == "8080"
    )
    assert "healthcheck" not in found and SOCKET_LABEL not in found["labels"]
    assert len(found["volumes"]) == 1


def test_llamacpp_runs_the_pinned_revision_of_the_file(docker: FakeDocker) -> None:
    wanted = server("qwen3.8-27b-gguf")
    cache_gguf(docker.home, revision="0000")  # sorts before the pinned one
    command = service(make_launcher(docker), wanted)["command"]
    assert f"/snapshots/{wanted.revision}/" in flag(command, "--model")


def test_llamacpp_file_of_another_revision_does_not_count(docker: FakeDocker) -> None:
    forget(docker, "ggml-org/Qwen3.8-27B-GGUF")
    cache_gguf(docker.home, revision="0000")
    with pytest.raises(LauncherError, match="@ 04022f64 is not in the Hugging Face cache"):
        make_launcher(docker).render(server("qwen3.8-27b-gguf"))


def test_llamacpp_file_that_is_not_downloaded_is_reported(docker: FakeDocker) -> None:
    forget(docker, "ggml-org/Qwen3.8-27B-GGUF")
    with pytest.raises(LauncherError, match="fetch qwen3.8-27b-gguf"):
        make_launcher(docker).render(server("qwen3.8-27b-gguf"))
    with pytest.raises(LauncherError, match="model file is not in the cache"):
        make_launcher(docker).up([server("qwen3.8-27b-gguf")])
    assert not docker.started


# --------------------------------------------------------------------------------------------
# up, wait, down, status
# --------------------------------------------------------------------------------------------


def test_up_refuses_a_taken_name_or_port(docker: FakeDocker) -> None:
    embed = server("embed-8b", options=ON_A_PORT)
    with pytest.raises(LauncherError, match="port 8010 is in use"):
        make_launcher(docker, in_use=lambda port: True).up([embed])
    make_launcher(docker).up([embed])
    with pytest.raises(LauncherError, match="already exists"):
        make_launcher(docker).up([embed])
    with pytest.raises(LauncherError, match="on its own port"):
        make_launcher(docker).up([server("parse"), server("parse")])


def test_up_stops_a_container_published_beyond_loopback(docker: FakeDocker) -> None:
    docker.publish = "0.0.0.0"
    with pytest.raises(LauncherError, match="beyond loopback"):
        make_launcher(docker).up([server("embed-8b", options=ON_A_PORT)])
    assert not docker.containers


def not_ready(*_: Any) -> float:
    raise TimeoutError


def test_wait_reports_the_log_of_a_server_that_exits(docker: FakeDocker) -> None:
    launcher = make_launcher(docker, ready=not_ready)
    launcher.up([server("embed-8b")], wait=False)
    docker.exit_on_logs, docker.log = True, "ValueError: not enough memory\nINFO bye\n"
    with pytest.raises(LauncherError, match="not enough memory") as failed:
        launcher.wait(EMBED, 8010)
    assert "bye" not in str(failed.value) and docker.followed == [EMBED]


def test_wait_reports_the_last_lines_when_none_names_an_error(docker: FakeDocker) -> None:
    launcher = make_launcher(docker, ready=not_ready)
    launcher.up([server("embed-8b")], wait=False)
    docker.exit_on_logs, docker.log = True, "Killed\n"
    with pytest.raises(LauncherError, match="Killed"):
        launcher.wait(EMBED, 8010)


def test_a_followed_log_keeps_what_was_printed_before_the_command_ended() -> None:
    log = FollowedLog([sys.executable, "-c", "import sys; print('boom', file=sys.stderr)"])
    try:
        assert "boom" in log.read()
    finally:
        log.close()


def test_closing_a_followed_log_ends_its_command() -> None:
    log = FollowedLog([sys.executable, "-c", "import time; time.sleep(60)"])
    assert log.read(timeout_s=0) == ""
    log.close()


def test_wait_times_out_and_leaves_the_server(docker: FakeDocker) -> None:
    launcher = make_launcher(docker, ready=not_ready)
    launcher.up([server("embed-8b")], wait=False)
    with pytest.raises(LauncherError, match="still starting"):
        launcher.wait(EMBED, 8010, timeout_s=0)
    assert docker.containers


def test_down_stops_only_labelled_containers(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("embed-8b"), server("embed-1b"), server("rerank-8b")])
    docker.containers["someone-elses"] = FakeContainer()
    assert launcher.down(["embed-1b"]) == ["aie-local-llm-embed-1b"]
    assert launcher.down() == [EMBED, "aie-local-llm-rerank-8b"]
    assert list(docker.containers) == ["someone-elses"]


def test_status_shows_model_address_and_memory(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = make_launcher(docker)
    assert "No model containers" in launcher.status()[0]
    launcher.up([server("embed-8b", options=ON_A_PORT)])
    monkeypatch.setattr("app.aux_models.launcher.gpu_memory_mib", lambda name: 1234)
    row = launcher.status()[1]
    for part in ("Embed-8B-BF16", "127.0.0.1:8010", "ready", "1234 MiB"):
        assert part in row


# --------------------------------------------------------------------------------------------
# What fits
# --------------------------------------------------------------------------------------------


def short_of(docker: FakeDocker, available: float, **kwargs: Any) -> Launcher:
    return make_launcher(docker, memory=lambda: HostMemory(available, TOTAL), **kwargs)


def test_a_model_that_does_not_fit_is_not_started(docker: FakeDocker) -> None:
    make_launcher(docker).up([server("embed-8b")])
    started = len(docker.started)
    with pytest.raises(LauncherError) as refused:
        short_of(docker, 40, usage=lambda name: (20.0, 4.0)).up([server("gemma-4-26b")])
    message = str(refused.value)
    assert "gemma-4-26b needs 35.0 GiB (28 GPU + 7 host): does not fit" in message
    assert "down embed-8b" in message and "--force" in message
    assert len(docker.started) == started
    assert not make_launcher(docker).queue.tickets()


def test_force_starts_it_anyway(docker: FakeDocker) -> None:
    short_of(docker, 10).up([server("gemma-4-26b")], force=True)
    assert list(docker.containers) == ["aie-local-llm-gemma-4-26b"]


def test_several_models_are_checked_together_before_any_starts(docker: FakeDocker) -> None:
    # 41.5 and 35 GiB each fit into 80 less the reserve; together they do not.
    with pytest.raises(LauncherError, match="need 76.5 GiB"):
        short_of(docker, 80).up([server("qwen3.5-9b"), server("gemma-4-26b")])
    assert not docker.started


def test_growth_still_due_counts_against_a_new_model(docker: FakeDocker) -> None:
    make_launcher(docker).up([server("qwen3.5-9b")])
    # It holds 10 of its 41.5 GiB, so 31.5 of the 60 available are spoken for.
    launcher = short_of(docker, 60, usage=lambda name: (8.0, 2.0))
    with pytest.raises(LauncherError, match="short by 14.5 GiB"):
        launcher.up([server("gemma-4-26b")])
    full = short_of(docker, 60, usage=lambda name: (35.0, 5.0))
    full.up([server("gemma-4-26b")])


def test_check_lists_what_holds_memory_and_gives_the_verdict(docker: FakeDocker) -> None:
    launcher = short_of(docker, 45, usage=lambda name: (30.0, 5.0))
    make_launcher(docker).up([server("qwen3.5-9b")])
    launcher.queue.directory.mkdir(parents=True, exist_ok=True)
    launcher.queue.join("parse", 4.9, 4)
    report = "\n".join(launcher.check([server("gemma-4-26b")]))
    assert re.search(r"qwen3.5-9b\s+running\s+41.5\s+35.0\s+6.5", report)
    assert re.search(r"parse\s+queued\s+8.9\s+0.0\s+-", report)
    assert re.search(r"= free for a new model\s+21.6", report)
    assert "short by 13.4 GiB" in report and "down qwen3.5-9b" in report


# --------------------------------------------------------------------------------------------
# One launch at a time
# --------------------------------------------------------------------------------------------


def test_a_launch_waits_while_another_model_loads(docker: FakeDocker) -> None:
    make_launcher(docker).up([server("embed-8b")], wait=False)
    waits: list[float] = []
    lines: list[str] = []
    launcher = make_launcher(
        docker,
        alive=lambda at: at != str(socket_of(docker, "embed-8b")) or len(waits) >= 2,
        sleep=waits.append,
        echo=lines.append,
    )
    launcher.up([server("parse")])
    assert len(waits) == 2
    assert "parse: waiting for embed-8b (loading); position 1" in lines
    assert not launcher.queue.tickets()


def test_a_launch_waits_behind_the_queue_and_gives_up(docker: FakeDocker) -> None:
    launcher = make_launcher(docker, clock=iter(range(0, 10_000, 100)).__next__)
    launcher.queue.directory.mkdir(parents=True, exist_ok=True)
    launcher.queue.join("embed-8b", 25, 4.5)
    with pytest.raises(LauncherError, match="embed-8b is still queued"):
        launcher.up([server("parse")], queue_timeout_s=150)
    assert [t.name for t in launcher.queue.tickets()] == ["embed-8b"]
    assert not docker.started


def test_the_same_model_is_not_queued_twice(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.queue.directory.mkdir(parents=True, exist_ok=True)
    launcher.queue.join("parse", 4.9, 4)
    with pytest.raises(LauncherError, match="already queued: parse"):
        launcher.up([server("parse")])


def test_the_check_is_repeated_at_the_head_of_the_queue(docker: FakeDocker) -> None:
    # Memory is read to size the server, then on joining, then at the head of the queue.
    readings = iter([HostMemory(115.0, TOTAL)] * 2 + [HostMemory(20.0, TOTAL)] * 2)
    launcher = make_launcher(docker, memory=lambda: next(readings))
    with pytest.raises(LauncherError, match="does not fit"):
        launcher.up([server("gemma-4-26b")])
    assert not docker.started and not launcher.queue.tickets()


def test_up_leaves_the_queue_after_a_failure(docker: FakeDocker) -> None:
    docker.network = "bridge"
    launcher = make_launcher(docker)
    with pytest.raises(LauncherError, match="has a network"):
        launcher.up([server("parse"), server("embed-8b")])
    assert not launcher.queue.tickets()


# --------------------------------------------------------------------------------------------
# A model with its own files
# --------------------------------------------------------------------------------------------


def chat_server(sha_of: bytes = b"vocabulary") -> Server:
    """gpt-oss, with its vocabulary file swapped for a small stand-in."""
    wanted = CacheFile(
        path="tiktoken/vocab",
        url="https://example.invalid/vocab",
        sha256=hashlib.sha256(sha_of).hexdigest(),
    )
    return dataclasses.replace(server("gpt-oss-120b"), files=(wanted,))


def test_chat_command_has_the_entry_settings(docker: FakeDocker) -> None:
    found = service(make_launcher(docker), server("gpt-oss-120b"))
    command = found["command"]
    assert found["container_name"] == "aie-local-llm-gpt-oss-120b"
    assert found["network_mode"] == "none" and "ports" not in found
    assert float(flag(command, "--gpu-memory-utilization")) == pytest.approx(75 / TOTAL, abs=1e-4)
    assert flag(command, "--max-model-len") == "32768"
    assert flag(command, "--reasoning-parser") == "openai_gptoss"
    assert found["environment"]["TIKTOKEN_ENCODINGS_BASE"] == "/tmp/.cache/tiktoken"
    assert flag(command, "--revision") == CATALOGUE.models["gpt-oss-120b"].revision
    assert found["environment"]["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize(
    ("name", "reasoning", "tools"),
    [("gemma-4-26b", "gemma4", "gemma4"), ("qwen3.8-27b", "qwen3", "qwen3_coder")],
)
def test_other_chat_models_have_their_parsers(
    docker: FakeDocker, name: str, reasoning: str, tools: str
) -> None:
    found = service(make_launcher(docker), server(name))
    command = found["command"]
    assert flag(command, "--reasoning-parser") == reasoning
    assert flag(command, "--tool-call-parser") == tools
    assert not any(key.startswith("TIKTOKEN") for key in found["environment"])


def test_fetch_leaves_out_the_skipped_paths(docker: FakeDocker) -> None:
    make_launcher(docker).fetch([chat_server()])
    (repo,) = docker.hub.downloads
    assert repo == Repo(
        "openai/gpt-oss-120b", chat_server().revision, skip=("original/*", "metal/*")
    )


def test_fetch_that_leaves_the_model_incomplete_is_reported(docker: FakeDocker) -> None:
    forget(docker, "openai/gpt-oss-120b")
    docker.hub.complete = False
    with pytest.raises(LauncherError, match="weights are not all in the cache, even after"):
        make_launcher(docker).fetch([chat_server()])


def test_cache_file_is_downloaded_once_and_checked(docker: FakeDocker) -> None:
    fetched: list[str] = []

    def download(url: str) -> bytes:
        fetched.append(url)
        return b"vocabulary"

    target = docker.home / ".cache/aux/tiktoken/vocab"
    target.unlink()
    launcher = make_launcher(docker, download=download)
    launcher.fetch([chat_server()])
    assert target.read_bytes() == b"vocabulary"
    launcher.fetch([chat_server()])
    assert len(fetched) == 1
    target.write_bytes(b"damaged")
    with pytest.raises(LauncherError, match="a file it needs"):
        launcher.up([chat_server()])
    launcher.fetch([chat_server()])
    assert len(fetched) == 2 and target.read_bytes() == b"vocabulary"


def test_cache_file_with_the_wrong_checksum_is_not_kept(docker: FakeDocker) -> None:
    target = docker.home / ".cache/aux/tiktoken/vocab"
    target.unlink()
    with pytest.raises(LauncherError, match="checksum"):
        make_launcher(docker).fetch([chat_server(sha_of=b"something else")])
    assert not target.exists()


@pytest.mark.parametrize("path", ["/etc/x", "../x", "a/../../x"])
def test_cache_file_stays_inside_the_cache(path: str) -> None:
    with pytest.raises(ValueError, match="inside the cache"):
        CacheFile(path=path, url="https://example.invalid/x", sha256="0" * 64)


# --------------------------------------------------------------------------------------------
# Command line, wrappers and the stop script
# --------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    prefixes = ("NEMOTRON_", "CHAT_", "DECISION_", "VLLM_", "SGLANG_", "LLAMACPP_", "LMCACHE_")
    for name in list(os.environ):
        if name.startswith(prefixes):
            monkeypatch.delenv(name)


def test_cli_dry_run_starts_nothing_and_shows_the_verdict(
    docker: FakeDocker, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["up", "embed-8b", "parse", "--dry-run"]
    assert main(argv, make_launcher(docker)) == 0
    out, err = capsys.readouterr()
    names = [d["name"] for d in yaml.safe_load_all(out)]
    assert names == ["aie-local-llm-embed-8b", "aie-local-llm-parse"] and "fits" not in out
    assert "embed-8b parse need 39.9 GiB" in err and "fits." in err
    assert not any(c[0] in ("compose", "run", "pull", "stop", "rm") for c in docker.calls)
    assert not make_launcher(docker).queue.tickets()


def test_cli_wrapper_arguments_use_the_default_only_without_names(
    docker: FakeDocker, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_MODEL", "openai/gpt-oss-120b")
    wrapper_args = ["up", "--default", "qwen3.5-9b", "--env-prefix", "VLLM_", "--dry-run"]
    assert main(wrapper_args, make_launcher(docker)) == 0
    assert "aie-local-llm-gpt-oss-120b" in capsys.readouterr().out
    assert main([*wrapper_args, "gemma-4-26b"], make_launcher(docker)) == 0
    out, err = capsys.readouterr()
    assert "aie-local-llm-gemma-4-26b" in out and "VLLM_MODEL is ignored" in err


def test_cli_up_check_wait_status_down(
    docker: FakeDocker, capsys: pytest.CaptureFixture[str]
) -> None:
    lines: list[str] = []
    launcher = make_launcher(docker, echo=lines.append)
    assert main(["up", "embed-8b", "rerank-8b", "parse"], launcher) == 0
    assert len(docker.containers) == 3 and sum("is ready" in line for line in lines) == 3
    assert main(["check"], launcher) == 0
    assert "rerank-8b" in capsys.readouterr().out
    assert main(["wait", "embed-8b"], launcher) == 0
    assert main(["down", "parse"], launcher) == 0
    assert len(docker.containers) == 2
    assert main(["down", "all"], launcher) == 0
    assert not docker.containers
    assert main(["down", "all"], launcher) == 0
    assert "Nothing to stop." in capsys.readouterr().out
    assert main(["wait", "all"], launcher) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["up"],
        ["up", "nope"],
        ["up", "embed-8b", "parse", "--port", "8100"],
        ["up", "parse", "--text-only"],
        ["check", "nope"],
        ["fetch", "nope"],
        ["fetch", "embed-8b", "parse", "--model", "org/x"],
    ],
)
def test_cli_reports_mistakes(docker: FakeDocker, argv: list[str]) -> None:
    assert main(argv, make_launcher(docker)) == 1
    assert not docker.calls


def test_cli_lists_the_models(docker: FakeDocker, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list"], make_launcher(docker)) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in CATALOGUE.models)


def fake_program(tmp_path: Path, name: str, script: str) -> dict[str, str]:
    program = tmp_path / "bin" / name
    program.parent.mkdir(exist_ok=True)
    program.write_text(f"#!/bin/bash\n{script}")
    program.chmod(0o755)
    return {"PATH": f"{program.parent}:{os.environ['PATH']}", "HOME": str(tmp_path)}


def run_wrapper(tmp_path: Path, script: str, env: dict[str, str], *args: str) -> list[str]:
    """What the script runs: the ``uv`` arguments and the variables it sets."""
    # A copy, so that no .env beside the repository is loaded.
    copy = tmp_path / "repo/docker" / script / "run.sh"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text((REPO / "docker" / script / "run.sh").read_text())
    fake = 'echo "$PWD"; echo "$@"; env | grep -E "^(VLLM|SGLANG|LLAMACPP)_" || true\n'
    base = fake_program(tmp_path, "uv", fake)
    out = subprocess.run(
        ["bash", str(copy), *args],
        capture_output=True,
        text=True,
        env=base | env,
        cwd=tmp_path,
        check=True,
    ).stdout.splitlines()
    assert out[0] == str(tmp_path / "repo")
    return out[1:]


@pytest.mark.parametrize(
    ("script", "default", "prefix"),
    [
        ("nemotron-embed", "embed-8b", "NEMOTRON_EMBED_"),
        ("nemotron-rerank", "rerank-8b", "NEMOTRON_RERANK_"),
        ("nemotron-parse", "parse", "NEMOTRON_PARSE_"),
        ("vllm", "qwen3.5-9b", "VLLM_"),
        ("vllm-lmcache", "qwen2.5-3b-lmcache", "VLLM_"),
        ("sglang", "qwen2.5-3b-sglang", "SGLANG_"),
        ("llamacpp", "qwen3.8-27b-gguf", "LLAMACPP_"),
    ],
)
def test_run_sh_calls_the_launcher(tmp_path: Path, script: str, default: str, prefix: str) -> None:
    out = run_wrapper(tmp_path, script, {}, "--no-wait")
    command = f"run python -m app.aux_models up --default {default} --env-prefix {prefix} --no-wait"
    assert out[0] == command
    assert CATALOGUE.models[default].launchable


@pytest.mark.parametrize(
    ("script", "given", "expected"),
    [
        ("vllm", {"VLLM_MTP_TOKENS": "3"}, 'VLLM_EXTRA_ARGS= --speculative-config {"method":'),
        ("vllm-lmcache", {"VLLM_LMCACHE_IMAGE": "x:1"}, "VLLM_IMAGE=x:1"),
        ("sglang", {"SGLANG_CONTEXT_LENGTH": "128"}, "SGLANG_MAX_MODEL_LEN=128"),
        ("sglang", {"SGLANG_MEM_FRACTION_STATIC": "0.2"}, "SGLANG_GPU_MEMORY_UTILIZATION=0.2"),
        ("llamacpp", {"LLAMACPP_HF_FILE": "f.gguf"}, "LLAMACPP_GGUF=f.gguf"),
        ("llamacpp", {"LLAMACPP_PARALLEL": "4"}, "LLAMACPP_EXTRA_ARGS=--parallel 4"),
    ],
)
def test_run_sh_translates_its_own_variables(
    tmp_path: Path, script: str, given: dict[str, str], expected: str
) -> None:
    out = run_wrapper(tmp_path, script, given)
    assert any(line.startswith(expected) for line in out), out


def test_run_sh_reads_the_env_file(tmp_path: Path) -> None:
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo/.env").write_text("VLLM_PORT=8111\n")
    assert "VLLM_PORT=8111" in run_wrapper(tmp_path, "vllm", {})


def test_stop_script_stops_the_project_containers(tmp_path: Path) -> None:
    log = tmp_path / "stopped"
    script = (
        'if [[ "$*" == *"name=^aie-local-llm-"* ]]; then echo aie-local-llm-parse; fi\n'
        f'if [ "$1" = stop ] || [ "$1" = rm ]; then echo "$1 ${{@: -1}}" >> {log}; fi\n'
    )
    subprocess.run(
        ["bash", str(REPO / "docker/stop.sh")],
        env=fake_program(tmp_path, "docker", script),
        check=True,
        capture_output=True,
    )
    assert log.read_text().splitlines() == ["stop aie-local-llm-parse", "rm aie-local-llm-parse"]


# --------------------------------------------------------------------------------------------
# Starting without downloading
# --------------------------------------------------------------------------------------------


def fetched(docker: FakeDocker) -> list[object]:
    """What would pull an image or download a model."""
    return [c for c in docker.calls if c[0] == "pull"] + list(docker.hub.downloads)


def test_a_start_cannot_reach_the_hub_or_a_registry(docker: FakeDocker) -> None:
    make_launcher(docker, started_by="gateway").up([server("embed-8b")])
    (document,) = docker.started
    found = document["services"]["server"]
    assert found["pull_policy"] == "never" and found["environment"]["HF_HUB_OFFLINE"] == "1"
    assert "HF_TOKEN" not in found["environment"] and not fetched(docker)
    (container,) = make_launcher(docker).containers()
    assert container.started_by == "gateway"


def test_a_start_by_hand_is_not_marked_as_the_gateways(docker: FakeDocker) -> None:
    make_launcher(docker).up([server("embed-8b")])
    assert make_launcher(docker).containers()[0].started_by == ""


@pytest.mark.parametrize(
    ("name", "arrange", "reason"),
    [
        ("embed-8b", "no image", "image is not on this machine"),
        ("embed-8b", "no model", "weights are not all in the cache"),
        ("embed-8b", "a shard short", "weights are not all in the cache"),
        ("kev-4b", "no base", "weights are not all in the cache"),
        ("parse", "no draft", "draft model is not in the cache"),
        ("gpt-oss-120b", "as it is", "a file it needs"),
        ("rerank-8b", "no template", "chat template has not been generated"),
        ("qwen3.8-27b-gguf", "no model", "model file is not in the cache"),
    ],
)
def test_nothing_is_downloaded_for_a_start(
    docker: FakeDocker, name: str, arrange: str, reason: str
) -> None:
    wanted = server(name)
    snapshot = make_launcher(docker)._snapshot(wanted.model, str(wanted.revision))
    if arrange == "no image":
        docker.images_present = False
    elif arrange == "no model":
        forget(docker, wanted.model)
    elif arrange == "a shard short":
        (snapshot / "model-2.safetensors").unlink()
    elif arrange == "no base":
        assert wanted.base
        forget(docker, wanted.base[0])
    elif arrange == "no draft":
        shutil.rmtree(snapshot / "dflash2")
    elif arrange == "no template":
        shutil.rmtree(docker.templates)
    with pytest.raises(LauncherError, match=reason) as refused:
        make_launcher(docker).up([wanted])
    assert f"uv run python -m app.aux_models fetch {name}" in str(refused.value)
    assert not fetched(docker) and not docker.started


def test_nothing_starts_if_one_of_several_is_missing(docker: FakeDocker) -> None:
    forget(docker, server("embed-1b").model)
    with pytest.raises(LauncherError, match="fetch embed-1b"):
        make_launcher(docker).up([server("embed-8b"), server("embed-1b")])
    assert not docker.started and not make_launcher(docker).queue.tickets()


def test_an_adapter_needs_the_pinned_revision_of_its_base(docker: FakeDocker) -> None:
    decider = server("kev-4b")
    assert decider.base == ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b")
    launcher = make_launcher(docker)
    assert launcher.missing(decider) is None
    forget(docker, decider.base[0])
    cache_model(docker.home, "Qwen--Qwen3.5-4B-Base", "another")
    assert launcher.missing(decider) == "its weights are not all in the cache"


# --------------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["embed-8b", "rerank-8b", "parse", "kev-4b", "qwen3.5-9b", "qwen3.8-27b-gguf"]
)
def test_fetch_gets_what_a_start_needs(bare: FakeDocker, name: str) -> None:
    lines: list[str] = []
    wanted = server(name)
    launcher = make_launcher(bare, echo=lines.append)
    with pytest.raises(LauncherError, match="not started"):
        launcher.up([wanted])
    launcher.fetch([wanted])
    assert f"{name} is ready to start" in lines and not bare.started
    images = [wanted.image, *([wanted.bridge_image] if name == "kev-4b" else [])]
    assert [c for c in bare.calls if c[0] == "pull"] == [["pull", i] for i in images]
    launcher.up([wanted])
    assert len(bare.started) == 1


def test_fetch_gets_an_adapters_base_and_the_gguf_alone(bare: FakeDocker) -> None:
    make_launcher(bare).fetch([server("kev-4b"), server("qwen3.8-27b-gguf")])
    assert [r.name for r in bare.hub.downloads] == [
        "jaredpalmer/kev-4b",
        "Qwen/Qwen3.5-4B-Base",
        "ggml-org/Qwen3.8-27B-GGUF",
    ]
    assert bare.hub.downloads[-1].only == ("Qwen3.8-27B-Q8_0.gguf",)


def test_fetch_follows_an_unlisted_adapter_to_its_base(bare: FakeDocker) -> None:
    adapter = server("kev-4b", options=Options(model="org/adapter", memory_gib=11))
    plain = bare.hub.download

    def download(repo: Repo) -> None:
        plain(repo)
        if repo.name == "org/adapter":
            snapshot = bare.home / ".cache/huggingface/hub/models--org--adapter/snapshots/fetched"
            (snapshot / "adapter_config.json").write_text('{"base_model_name_or_path": "org/b"}')

    bare.hub.download = download  # type: ignore[method-assign]
    make_launcher(bare).fetch([adapter])
    assert [r.name for r in bare.hub.downloads] == ["org/adapter", "org/b"]


def test_fetch_makes_a_template_without_a_network_and_keeps_it(bare: FakeDocker) -> None:
    launcher = make_launcher(bare)
    rerank = server("rerank-8b")

    def made() -> list[list[str]]:
        return [c for c in bare.calls if "--entrypoint" in c]

    launcher.fetch([rerank])
    launcher.fetch([rerank])
    (call,) = made()  # kept for its revision
    assert flag(call, "--network") == "none" and "HF_HUB_OFFLINE=1" in call
    assert "HF_TOKEN" not in call
    other = server("rerank-8b", options=Options(model="org/other", memory_gib=9))
    launcher.fetch([other])
    launcher.fetch([other])
    assert len(made()) == 3  # without a revision, every fetch
    launcher.up([rerank])
    name = flag(bare.started[0]["services"]["server"]["command"], "--chat-template")
    assert name == f"/templates/{launcher.template_name(rerank)}" and str(rerank.revision) in name


def test_fetch_reports_a_missing_draft(bare: FakeDocker) -> None:
    bare.hub.has_draft = False
    with pytest.raises(LauncherError, match="DRAFT_TOKENS=0"):
        make_launcher(bare).fetch([server("parse")])


def test_a_fetch_dry_run_only_reports(bare: FakeDocker) -> None:
    lines: list[str] = []
    bare.hub.sizes = {"jaredpalmer/kev-4b": 130_000_000, "Qwen/Qwen3.5-4B-Base": 8_200_000_000}
    make_launcher(bare, echo=lines.append).fetch(
        [server("kev-4b"), server("gpt-oss-120b")], dry_run=True
    )
    report = "\n".join(lines)
    assert "lmsysorg/sglang:v0.5.23  to pull" in report
    assert "alpine/socat:1.8.1.3  to pull" in report
    assert "jaredpalmer/kev-4b @ 591dcb5b  130.0 MB to download" in report
    assert "tiktoken/o200k_base.tiktoken  to download" in report
    assert "Model files to download: 8.3 GB; free on disk: 1000.0 GB" in report
    assert not fetched(bare) and not any(c[0] == "run" for c in bare.calls)


def test_fetch_refuses_what_would_not_fit_on_the_disk(bare: FakeDocker) -> None:
    bare.hub.sizes = {"nvidia/Nemotron-3.5-Embed-8B-BF16": 17_000_000_000}
    with pytest.raises(LauncherError, match="not enough disk space for 17.0 GB"):
        make_launcher(bare, disk_free=lambda path: 10**9).fetch([server("embed-8b")])
    assert not fetched(bare)


def test_fetch_reports_a_failed_download(bare: FakeDocker) -> None:
    bare.hub.error = "could not look up x: 401"
    with pytest.raises(LauncherError, match="401"):
        make_launcher(bare).fetch([server("embed-8b")])


def test_fetch_names_the_revisions_no_entry_pins_and_keeps_them(docker: FakeDocker) -> None:
    lines: list[str] = []
    wanted = server("embed-8b")
    cache_model(docker.home, "nvidia--Nemotron-3.5-Embed-8B-BF16", "0ld")
    launcher = make_launcher(docker, echo=lines.append)
    launcher.fetch([wanted], pinned={wanted.model: {wanted.revision}})
    assert "uv run hf cache rm 0ld" in lines[-1] and str(wanted.revision) not in lines[-1]
    assert launcher._snapshot(wanted.model, "0ld").is_dir()
    # A revision asked for by name is not one to remove.
    lines.clear()
    other = server("embed-8b", options=Options(revision="0ld"))
    launcher.fetch([other], pinned={wanted.model: {wanted.revision}})
    assert not any("cache rm" in line for line in lines)
    # An entry that follows the default branch asks for no revision in particular.
    lines.clear()
    launcher.fetch([wanted], pinned={wanted.model: {wanted.revision, None}})
    assert not any("cache rm" in line for line in lines)


@pytest.mark.parametrize(
    ("argv", "repos", "command"),
    [
        (["--model", "org/other"], ["org/other"], "fetch qwen3.5-9b --model org/other"),
        (["--revision", "abc"], ["Qwen/Qwen3.5-9B"], "fetch qwen3.5-9b --revision abc"),
        (["--image", "vllm:test"], ["Qwen/Qwen3.5-9B"], "fetch qwen3.5-9b --image vllm:test"),
    ],
)
def test_the_suggested_command_fetches_what_was_asked_for(
    bare: FakeDocker, argv: list[str], repos: list[str], command: str
) -> None:
    variables = {"--model": "VLLM_MODEL", "--revision": "VLLM_REVISION", "--image": "VLLM_IMAGE"}
    env = {variables[argv[0]]: argv[1], "VLLM_GPU_MEMORY_UTILIZATION": "0.2"}
    wanted = resolve(CATALOGUE, "qwen3.5-9b", env=env, env_prefix="VLLM_", named=False)
    with pytest.raises(LauncherError, match=command):
        make_launcher(bare).up([wanted])
    assert main(["fetch", "qwen3.5-9b", *argv], make_launcher(bare)) == 0
    assert [r.name for r in bare.hub.downloads] == repos
    make_launcher(bare).up([wanted])


def test_cli_fetches_another_gguf_file(bare: FakeDocker) -> None:
    argv = ["fetch", "qwen3.8-27b-gguf", "--gguf", "other.gguf"]
    assert main(argv, make_launcher(bare)) == 0
    assert bare.hub.downloads == [Repo("ggml-org/Qwen3.8-27B-GGUF", None, only=("other.gguf",))]


# --------------------------------------------------------------------------------------------
# A server on a Unix socket, without a network
# --------------------------------------------------------------------------------------------


def socket_of(docker: FakeDocker, name: str = "qwen3.5-9b") -> Path:
    return docker.sockets / name / "server.sock"


def test_a_socket_server_has_no_network_port_or_token(docker: FakeDocker) -> None:
    found = service(make_launcher(docker), server("qwen3.5-9b"))

    assert found["network_mode"] == "none" and "ports" not in found
    assert flag(found["command"], "--uds") == "/run/aie/server.sock"
    assert f"{socket_of(docker).parent}:/run/aie" in found["volumes"]
    assert found["environment"]["HF_HUB_OFFLINE"] == "1"
    assert "HF_TOKEN" not in found["environment"]
    assert found["labels"][SOCKET_LABEL] == str(socket_of(docker))
    assert found["labels"][PORT_LABEL] == ""


@pytest.mark.parametrize(
    ("kwargs", "port"),
    [
        ({"options": Options(tcp=True)}, 8000),
        ({"options": Options(port=8500)}, 8500),
        ({"env": {"VLLM_PORT": "8111"}, "env_prefix": "VLLM_", "named": False}, 8111),
    ],
)
def test_asking_for_a_port_publishes_one_instead(
    docker: FakeDocker, kwargs: dict[str, Any], port: int
) -> None:
    found = service(make_launcher(docker), server("qwen3.5-9b", **kwargs))

    assert found["ports"] == [f"127.0.0.1:{port}:8000"]
    assert found["network_mode"] == "bridge" and "--uds" not in found["command"]
    assert "HF_TOKEN" not in found["environment"] and found["labels"][PORT_LABEL] == str(port)
    assert SOCKET_LABEL not in found["labels"]


def test_every_server_is_on_a_socket(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)

    for name, entry in CATALOGUE.models.items():
        document = yaml.safe_load(launcher.render(server(name)))
        found = document["services"]["server"]
        assert found["network_mode"] == "none" and "ports" not in found, name
        assert ("bridge" in document["services"]) == (entry.runtime == "sglang"), name
        assert ("--uds" in found["command"]) == (entry.runtime == "vllm"), name


def test_an_unlisted_checkpoint_on_vllm_is_on_a_socket_too() -> None:
    options = Options(model="org/another-embedder", memory_gib=8)
    assert server("embed-8b", options=options).unix_socket


def test_up_makes_a_private_directory_and_removes_an_old_socket(docker: FakeDocker) -> None:
    path = socket_of(docker)
    path.parent.mkdir(parents=True, mode=0o755)
    path.touch()  # left by the last run
    said: list[str] = []
    waited: list[str] = []

    def ready(url: str, *_: Any) -> float:
        waited.append(url)
        return 1.0

    # Something else on the entry's port does not matter.
    launcher = make_launcher(docker, in_use=lambda port: True, echo=said.append, ready=ready)
    launcher.up([server("qwen3.5-9b")])

    assert not path.exists()
    for directory in (path.parent, path.parent.parent):
        assert directory.stat().st_mode & 0o777 == 0o700
    assert waited == ["http://aie-local-llm-qwen3.5-9b.socket/v1"]
    assert any("without a network" in line and str(path) in line for line in said)


def test_up_stops_a_socket_server_that_has_a_network(docker: FakeDocker) -> None:
    docker.network = "bridge"
    with pytest.raises(LauncherError, match="has a network"):
        make_launcher(docker).up([server("qwen3.5-9b")])
    assert not docker.containers


def test_a_socket_path_that_is_too_long_is_refused(docker: FakeDocker) -> None:
    launcher = make_launcher(docker, socket_dir="~/" + "s" * 100)
    with pytest.raises(LauncherError, match="too long for a socket"):
        launcher.up([server("qwen3.5-9b")])
    assert not docker.started


def test_a_socket_server_is_asked_on_its_socket(docker: FakeDocker) -> None:
    asked: list[int | str] = []

    def alive(at: int | str) -> bool:
        asked.append(at)
        return True

    launcher = make_launcher(docker, alive=alive)
    launcher.up([server("qwen3.5-9b")], wait=False)
    [container] = launcher.containers()

    assert container.at == str(socket_of(docker)) == container.socket
    assert launcher.state(container) == "running" and asked == [container.socket]
    assert re.search(r"qwen3.5-9b.*Unix socket\s+ready", launcher.status()[1])


def test_tcp_option_prints_a_command_with_a_port(capsys: pytest.CaptureFixture[str]) -> None:
    launcher = Launcher(None, memory=lambda: HostMemory(115.0, TOTAL), run=no_containers)
    assert main(["up", "qwen3.5-9b", "--tcp", "--dry-run"], launcher) == 0
    printed = capsys.readouterr().out
    found = yaml.safe_load(printed)["services"]["server"]
    assert found["ports"] == ["127.0.0.1:8000:8000"] and "--uds" not in found["command"]


def no_containers(args: Sequence[str], **_: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(list(args), 0, "", "")


# --------------------------------------------------------------------------------------------
# SGLang's sidecar
# --------------------------------------------------------------------------------------------

DECIDER = "aie-local-llm-kev-4b"
SIDECAR = "aie-local-llm-kev-4b-bridge"


def test_the_sidecar_can_only_pass_bytes_to_its_server(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    decider = server("kev-4b")
    found = service(launcher, decider)
    bridge = service(launcher, decider, "bridge")
    directory = docker.sockets / "kev-4b"

    # The server has no network, and does not see the socket.
    assert found["network_mode"] == "none" and "ports" not in found
    assert found["environment"]["SGLANG_HOST_IP"] == "127.0.0.1"
    assert flag(found["command"], "--host") == "127.0.0.1"
    assert not any("/run/aie" in volume for volume in found["volumes"])

    assert bridge["network_mode"] == "service:server" and bridge["depends_on"] == ["server"]
    assert bridge["volumes"] == [f"{directory}:/run/aie"]
    assert bridge["image"] == decider.bridge_image and "@sha256:" in bridge["image"]
    assert bridge["user"] == found["user"] == f"{os.getuid()}:{os.getgid()}"
    assert bridge["read_only"] and bridge["cap_drop"] == ["ALL"]
    assert bridge["security_opt"] == ["no-new-privileges:true"] and bridge["mem_limit"] == "256m"
    assert not {"gpus", "environment", "ports", "ipc"} & set(bridge)
    listen, connect = bridge["command"]
    assert listen.startswith("UNIX-LISTEN:/run/aie/server.sock,fork")
    assert {"mode=600", "max-children=1024", "backlog=1024"} <= set(listen.split(","))
    assert connect == "TCP:127.0.0.1:30000"
    # One model, not two.
    assert bridge["labels"] == {SIDECAR_LABEL: DECIDER} and NAME_LABEL not in bridge["labels"]


def test_sglang_on_a_port_has_no_sidecar(docker: FakeDocker) -> None:
    text = make_launcher(docker).render(server("kev-4b", options=ON_A_PORT))
    assert list(yaml.safe_load(text)["services"]) == ["server"]
    assert "SGLANG_HOST_IP" not in text


def test_up_starts_a_server_and_its_sidecar_as_one_model(docker: FakeDocker) -> None:
    said: list[str] = []
    launcher = make_launcher(docker, echo=said.append)
    launcher.up([server("kev-4b")])

    assert list(docker.containers) == [DECIDER, SIDECAR]
    assert docker.containers[SIDECAR].network == f"container:id-{DECIDER}"
    assert [c.model_name for c in launcher.containers()] == ["kev-4b"]
    assert [row.name for row in launcher.account().rows] == ["kev-4b"]
    assert any("without a network" in line for line in said)


def test_the_compose_file_is_private(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("kev-4b")], wait=False)
    path = launcher.compose_path(server("kev-4b"))

    assert path == docker.home / ".cache/aie-local-llm-compose/kev-4b.yaml"
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert ["compose", "-f", str(path), "up", "-d"] in docker.calls


def test_a_dry_run_writes_no_file(docker: FakeDocker) -> None:
    assert main(["up", "kev-4b", "--dry-run"], make_launcher(docker)) == 0
    assert not (docker.home / ".cache/aie-local-llm-compose").exists()


def test_a_value_cannot_change_the_file_or_be_expanded(docker: FakeDocker) -> None:
    awkward = 'a: "b" $HOME ${X} # c'
    wanted = dataclasses.replace(server("qwen3.5-9b"), extra_args=["--x", awkward])
    command = service(make_launcher(docker), wanted)["command"]
    # Compose turns "$$" back into "$".
    assert flag(command, "--x").replace("$$", "$") == awkward
    assert "$HOME" not in flag(command, "--x").replace("$$", "")


@pytest.mark.parametrize("fault", ["sidecar exited", "sidecar elsewhere"])
def test_up_removes_a_server_whose_sidecar_is_not_beside_it(docker: FakeDocker, fault: str) -> None:
    if fault == "sidecar exited":
        docker.sidecar_state = "exited"
    else:
        plain = docker._compose

        def elsewhere(path: Path) -> tuple[int, str]:
            done = plain(path)
            docker.containers[SIDECAR].network = "bridge"
            return done

        docker._compose = elsewhere  # type: ignore[method-assign]
    with pytest.raises(LauncherError, match="sidecar is not running beside it"):
        make_launcher(docker).up([server("kev-4b")])
    assert not docker.containers


def test_a_failed_compose_reports_its_last_lines_and_leaves_nothing(docker: FakeDocker) -> None:
    docker.compose_error = "could not select device driver"
    with pytest.raises(LauncherError, match="could not select device driver"):
        make_launcher(docker).up([server("kev-4b")])
    assert not docker.containers and not make_launcher(docker).queue.tickets()


def test_down_stops_and_removes_both(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("kev-4b")])
    assert launcher.down(["kev-4b"]) == [DECIDER]
    assert not docker.containers
    stopped = [c[1] for c in docker.calls if c[0] == "stop"]
    assert stopped == [DECIDER, SIDECAR]


def test_the_log_of_a_server_that_exits_is_reported_and_its_sidecar_removed(
    docker: FakeDocker,
) -> None:
    launcher = make_launcher(docker, ready=not_ready)
    launcher.up([server("kev-4b")], wait=False)
    docker.exit_on_logs, docker.log = True, "ValueError: not enough memory\n"
    with pytest.raises(LauncherError, match="not enough memory"):
        launcher.wait(DECIDER, str(docker.sockets / "kev-4b/server.sock"))
    # The server stays, with its log.
    assert list(docker.containers) == [DECIDER]


@pytest.mark.parametrize("command", ["status", "down"])
def test_a_sidecar_left_behind_is_removed(docker: FakeDocker, command: str) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("kev-4b")])
    del docker.containers[DECIDER]  # removed by hand
    assert main([command, *(["all"] if command == "down" else [])], launcher) == 0
    assert not docker.containers


def test_a_sidecar_still_being_started_is_left_alone(docker: FakeDocker) -> None:
    docker.containers[DECIDER] = FakeContainer(state="created")
    docker.containers[SIDECAR] = FakeContainer({SIDECAR_LABEL: DECIDER}, state="created")
    assert make_launcher(docker).sweep() == []
    assert len(docker.containers) == 2


def test_a_stopped_server_is_replaced_by_the_next_start(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("kev-4b")])
    docker.containers[DECIDER].state = "exited"  # the sidecar is still running
    launcher.up([server("kev-4b")])
    assert [c.state for c in docker.containers.values()] == ["running", "running"]
    assert len(docker.started) == 2


def test_a_stopped_server_does_not_hold_up_other_launches(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("embed-8b")])
    docker.containers[EMBED].state = "exited"
    # Nothing answers for it, which must not be taken for a model that is still loading.
    waiting = make_launcher(docker, alive=lambda at: False, sleep=pytest.fail)
    waiting.up([server("embed-1b")], wait=False)
    assert len(docker.started) == 2


def test_wait_does_not_wait_for_a_stopped_server(
    docker: FakeDocker, capsys: pytest.CaptureFixture[str]
) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("embed-8b")])
    docker.containers[EMBED].state = "exited"
    assert main(["wait", "all"], launcher) == 1
    assert "nothing to wait for" in capsys.readouterr().err


def test_the_sidecars_image_is_needed_and_fetched(bare: FakeDocker) -> None:
    decider = server("kev-4b")
    launcher = make_launcher(bare)
    launcher.fetch([decider])
    bare.pulled.discard(str(decider.bridge_image))
    assert launcher.missing(decider) == "its image is not on this machine"
    # On a port there is no sidecar to need it.
    assert launcher.missing(server("kev-4b", options=ON_A_PORT)) is None
    launcher.fetch([decider])
    assert launcher.missing(decider) is None


# --------------------------------------------------------------------------------------------
# The LMCache server beside vLLM
# --------------------------------------------------------------------------------------------

LMCACHE = "aie-local-llm-qwen2.5-3b-lmcache"
CACHE = LMCACHE + "-cache"


@pytest.mark.parametrize("options", [Options(), ON_A_PORT], ids=["socket", "port"])
def test_the_lmcache_server_is_reached_only_by_its_server(
    docker: FakeDocker, options: Options
) -> None:
    launcher = make_launcher(docker)
    wanted = server("qwen2.5-3b-lmcache", options=options)
    found = service(launcher, wanted)
    cache = service(launcher, wanted, "cache")

    assert cache["network_mode"] == "service:server" and cache["depends_on"] == ["server"]
    assert flag(cache["command"], "--host") == "localhost"
    assert not {"ports", "volumes"} & set(cache)
    assert cache["image"] == found["image"] and cache["user"] == found["user"]
    # It copies caches to and from the server's GPU memory.
    assert cache["gpus"] == "all" and cache["ipc"] == "host"
    assert cache["cap_drop"] == ["ALL"] and cache["security_opt"] == ["no-new-privileges:true"]
    # A quick restart would leave it unused without a word.
    assert "restart" not in cache
    # Usage reports are off: on a port, the two have a way out.
    for one in (found, cache):
        assert one["environment"]["LMCACHE_TRACK_USAGE"] == "false"
    assert cache["labels"] == {SIDECAR_LABEL: LMCACHE}


@pytest.mark.parametrize("options", [Options(), ON_A_PORT], ids=["socket", "port"])
def test_up_and_down_treat_the_lmcache_server_as_part_of_its_model(
    docker: FakeDocker, options: Options
) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("qwen2.5-3b-lmcache", options=options)])
    assert list(docker.containers) == [LMCACHE, CACHE]
    assert [c.model_name for c in launcher.containers()] == ["qwen2.5-3b-lmcache"]
    launcher.down(["qwen2.5-3b-lmcache"])
    assert not docker.containers


@pytest.mark.parametrize("options", [Options(), ON_A_PORT], ids=["socket", "port"])
def test_up_removes_a_server_whose_lmcache_server_exited(
    docker: FakeDocker, options: Options
) -> None:
    docker.sidecar_state = "exited"
    with pytest.raises(LauncherError, match="sidecar is not running beside it"):
        make_launcher(docker).up([server("qwen2.5-3b-lmcache", options=options)])
    assert not docker.containers


def test_up_removes_a_server_whose_lmcache_server_exits_while_it_loads(
    docker: FakeDocker,
) -> None:
    def ready(*args: Any) -> float:
        docker.containers[CACHE].state = "exited"
        return 12.0

    with pytest.raises(LauncherError, match="sidecar is not running beside it"):
        make_launcher(docker, ready=ready).up([server("qwen2.5-3b-lmcache")])
    assert not docker.containers


def test_the_lmcache_servers_memory_is_its_models(docker: FakeDocker) -> None:
    holds = {LMCACHE: (40.0, 2.0), CACHE: (1.0, 19.0)}
    launcher = make_launcher(docker, usage=lambda name: holds[name])
    launcher.up([server("qwen2.5-3b-lmcache")], wait=False)
    (row,) = launcher.account().rows
    assert (row.used_gpu, row.used_host) == (41.0, 21.0)


def test_status_says_when_the_lmcache_server_is_down(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up([server("qwen2.5-3b-lmcache")], wait=False)
    assert "LMCache server down" not in "\n".join(launcher.status())
    docker.containers[CACHE].state = "exited"
    assert "ready, LMCache server down" in "\n".join(launcher.status())
    assert CACHE in docker.containers  # kept, with its log


def test_status_counts_the_lmcache_servers_gpu_memory(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    holds = {LMCACHE: 1000, CACHE: 200}
    monkeypatch.setattr("app.aux_models.launcher.gpu_memory_mib", holds.get)
    launcher = make_launcher(docker)
    launcher.up([server("qwen2.5-3b-lmcache")], wait=False)
    assert "1200 MiB" in "\n".join(launcher.status())


def test_only_a_vllm_server_has_an_lmcache_server() -> None:
    entry = CATALOGUE.models["qwen2.5-3b-sglang"].model_dump()
    with pytest.raises(ValueError, match="cache_server is for a vLLM server"):
        type(CATALOGUE.models["qwen2.5-3b-sglang"]).model_validate(
            entry | {"cache_server": {"l1_gib": 20}}
        )
