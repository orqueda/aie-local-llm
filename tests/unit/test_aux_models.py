"""The auxiliary model launcher, run against a stand-in ``docker``: no GPU, container or network."""

import dataclasses
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from app.aux_models.__main__ import main
from app.aux_models.config import AuxConfig, CacheFile, Server, flag_args, load_config, resolve
from app.aux_models.launcher import LABEL, MODEL_LABEL, PROFILE_LABEL, Launcher, LauncherError

REPO = Path(__file__).parents[2]
CONFIG = load_config()
PARSE_REVISION = CONFIG.services["parse"].profiles["reference"].revision
assert PARSE_REVISION


class FakeDocker:
    """Keeps a list of containers and answers the few subcommands the launcher uses."""

    def __init__(self, home: Path, templates: Path) -> None:
        self.home = home
        self.templates = templates
        self.calls: list[list[str]] = []
        self.containers: dict[str, dict[str, str]] = {}
        self.images_present = True
        self.publish = "127.0.0.1"
        self.has_draft = True
        self.has_model = True
        self.exit_on_logs = False
        self.log = "INFO starting\n"

    def __call__(
        self, args: Sequence[str], *, show: bool = False
    ) -> subprocess.CompletedProcess[str]:
        assert args[0] == "docker"
        call = list(args[1:])
        self.calls.append(call)
        code, out = 0, ""
        if call[0] == "ps" and call[-1] == "{{.Names}}":
            wanted = call[call.index("--filter") + 1].removeprefix("name=")
            out = "".join(f"{name}\n" for name in self.containers if wanted in name)
        elif call[:2] == ["image", "inspect"]:
            code = 0 if self.images_present else 1
        elif call[0] == "ps" and "--format" in call:
            out = "".join(
                self._row(n, c) for n, c in self.containers.items() if self._match(c, call)
            )
        elif call[0] == "ps":
            name = call[-1].removeprefix("name=^").removesuffix("$")
            out = f"id-{name}\n" if name in self.containers else ""
        elif call[:2] == ["run", "-d"]:
            labels = dict(
                v.split("=", 1) for f, v in zip(call, call[1:], strict=False) if f == "--label"
            )
            port = call[call.index("-p") + 1].split(":")[1]
            self.containers[call[call.index("--name") + 1]] = labels | {"port": port}
        elif call[0] == "run" and "original/*" in call:
            if self.has_model:
                cache_model(self.home, "openai--gpt-oss-120b", call[call.index("original/*") - 1])
        elif call[0] == "run" and any("snapshot_download" in a for a in call):
            if self.has_draft:
                cache_draft(self.home, call[-1] or "fetched")
        elif call[0] == "run":
            (self.templates / call[-1].removeprefix("/out/")).write_text("template")
        elif call[0] == "port":
            out = f"8000/tcp -> {self.publish}:{self.containers[call[1]]['port']}\n"
        elif call[0] == "stop":
            del self.containers[call[1]]
        elif call[0] == "logs":
            out = self.log
            if self.exit_on_logs:
                self.containers.clear()
        return subprocess.CompletedProcess(list(args), code, out, "")

    @staticmethod
    def _match(labels: dict[str, str], call: list[str]) -> bool:
        wanted = [
            v.removeprefix("label=")
            for f, v in zip(call, call[1:], strict=False)
            if f == "--filter"
        ]
        return all(
            (w.split("=", 1)[0] in labels)
            and ("=" not in w or labels[w.split("=", 1)[0]] == w.split("=", 1)[1])
            for w in wanted
        )

    @staticmethod
    def _row(name: str, labels: dict[str, str]) -> str:
        ports = f"127.0.0.1:{labels['port']}->8000/tcp"
        fields = [name, labels[LABEL], labels[PROFILE_LABEL], labels[MODEL_LABEL], "running", ports]
        return "\t".join(fields) + "\n"

    def server_calls(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["run", "-d"]]


def cache_draft(home: Path, revision: str, model: str = "nvidia--Nemotron-3.5-Parse") -> None:
    draft = home / f".cache/huggingface/hub/models--{model}/snapshots/{revision}/dflash2"
    draft.mkdir(parents=True)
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


@pytest.fixture
def docker(tmp_path: Path) -> FakeDocker:
    (tmp_path / "templates").mkdir()
    return FakeDocker(tmp_path / "home", tmp_path / "templates")


def make_launcher(docker: FakeDocker, **kwargs: Any) -> Launcher:
    defaults: dict[str, Any] = {
        "run": docker,
        "home": docker.home,
        "template_dir": docker.templates,
        "in_use": lambda port: False,
        "ready": lambda *a: 12.0,
        "echo": lambda text: None,
        "memory": lambda: (115.0, 121.7),
        "download": lambda url: b"vocabulary",
    }
    return Launcher("~/.cache/aux", **{**defaults, **kwargs})


def flag(call: list[str], name: str) -> str:
    return call[call.index(name) + 1]


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


def test_every_profile_is_pinned_and_images_are_digests() -> None:
    assert list(CONFIG.services) == ["embed", "rerank", "parse", "chat"]
    for name, service in CONFIG.services.items():
        assert "@sha256:" in service.image
        assert service.exclusive == (name == "chat")
        assert service.profile == ("gpt-oss-120b" if name == "chat" else "reference")
        for profile in service.profiles.values():
            assert re.fullmatch("[0-9a-f]{40}", profile.revision or "")


@pytest.mark.parametrize(
    ("change", "message"),
    [({"image": "vllm:latest"}, "pinned by digest"), ({"profile": "none"}, "not one of")],
)
def test_bad_config_is_rejected(change: dict[str, str], message: str) -> None:
    data = CONFIG.model_dump()
    data["services"]["embed"] |= change
    with pytest.raises(ValueError, match=message):
        AuxConfig.model_validate(data)


def test_flag_values_are_rendered_and_ranges_expanded() -> None:
    args = flag_args(
        {"--a": {"x": True}, "--b": [1, "4..12..4"], "--c": True, "--d": None, "--e": 0.5}
    )
    assert args == ["--a", '{"x":true}', "--b", "1", "4", "8", "12", "--c", "--e", "0.5"]


def test_listed_model_override_selects_its_profile() -> None:
    env = {"NEMOTRON_EMBED_MODEL": "nvidia/Nemotron-3.5-Embed-8B-NVFP4"}
    server = resolve(CONFIG, "embed", env=env)
    assert server.profile == "quality" and server.flags["--runner"] == "pooling"
    assert server.revision == CONFIG.services["embed"].profiles["quality"].revision


def test_unlisted_model_takes_no_profile_flags_or_revision() -> None:
    server = resolve(CONFIG, "embed", env={"NEMOTRON_EMBED_MODEL": "org/other"})
    assert server.profile == "reference" and server.model == "org/other"
    assert server.revision is None and server.flags == CONFIG.services["embed"].flags
    assert not server.ignored


def test_revision_override_applies_without_a_profile() -> None:
    server = resolve(CONFIG, "embed", env={"NEMOTRON_EMBED_REVISION": "abc"})
    assert server.revision == "abc" and not server.ignored
    env = {"NEMOTRON_EMBED_MODEL": "org/other", "NEMOTRON_EMBED_REVISION": "abc"}
    assert resolve(CONFIG, "embed", env=env).revision == "abc"


# A listed model, an unlisted one and a revision: what a named profile must not take.
MODEL_VARIABLES = [
    ("MODEL", "nvidia/Nemotron-3.5-{}-8B-BF16"),
    ("MODEL", "org/other"),
    ("REVISION", "abc"),
]


@pytest.mark.parametrize("service", ["embed", "rerank"])
@pytest.mark.parametrize(("key", "value"), MODEL_VARIABLES)
def test_named_profile_decides_the_model_and_revision(service: str, key: str, value: str) -> None:
    variable = f"NEMOTRON_{service.upper()}_{key}"
    env = {variable: value.format(service.title())}
    server = resolve(CONFIG, service, "quality", env=env)
    profile = CONFIG.services[service].profiles["quality"]
    assert (server.model, server.revision) == (profile.model, profile.revision)
    assert server.flags == resolve(CONFIG, service, "quality").flags
    assert server.container.endswith(f"{service}-quality") and server.ignored == (variable,)


def test_named_profile_keeps_the_other_overrides() -> None:
    env = {
        "NEMOTRON_PARSE_MODEL": "org/other",
        "NEMOTRON_PARSE_REVISION": "abc",
        "NEMOTRON_PARSE_IMAGE": "vllm:test",
        "NEMOTRON_PARSE_PORT": "9012",
        "NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION": "0.05",
        "NEMOTRON_PARSE_MAX_MODEL_LEN": "4096",
        "NEMOTRON_PARSE_DRAFT_TOKENS": "8",
        "NEMOTRON_PARSE_EXTRA_ARGS": "--seed 1",
    }
    server = resolve(CONFIG, "parse", "reference", env=env)
    assert (server.image, server.port, server.draft_tokens) == ("vllm:test", 9012, 8)
    assert (server.gpu_memory_utilization, server.max_model_len) == ("0.05", "4096")
    assert server.extra_args == ["--seed", "1"] and server.revision == PARSE_REVISION
    assert server.ignored == ("NEMOTRON_PARSE_MODEL", "NEMOTRON_PARSE_REVISION")


def test_environment_overrides() -> None:
    env = {
        "NEMOTRON_RERANK_PORT": "9011",
        "NEMOTRON_RERANK_GPU_MEMORY_UTILIZATION": "0.2",
        "NEMOTRON_RERANK_EXTRA_ARGS": '--limit-mm-per-prompt {"image":2}',
    }
    server = resolve(CONFIG, "rerank", env=env)
    assert server.port == 9011 and server.gpu_memory_utilization == "0.2"
    assert server.extra_args == ["--limit-mm-per-prompt", '{"image":2}']
    assert resolve(CONFIG, "rerank", port=7000, env=env).port == 7000


@pytest.mark.parametrize("value", ["33", "-1", "many"])
def test_invalid_draft_length(value: str) -> None:
    with pytest.raises(ValueError, match="from 0 to 32"):
        resolve(CONFIG, "parse", env={"NEMOTRON_PARSE_DRAFT_TOKENS": value})


# --------------------------------------------------------------------------------------------
# The docker command
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("service", "port"), [("embed", 8010), ("rerank", 8011), ("parse", 8012)])
def test_command_publishes_on_loopback_and_passes_the_token_by_name(
    docker: FakeDocker, service: str, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    command = make_launcher(docker).command(resolve(CONFIG, service, env=os.environ))
    assert flag(command, "-p") == f"127.0.0.1:{port}:8000"
    assert "HF_TOKEN" in command and "hf_secret_value" not in " ".join(command)
    assert flag(command, "--name") == f"aie-local-llm-nemotron-{service}"
    assert flag(command, "--user") == f"{os.getuid()}:{os.getgid()}"
    assert f"{docker.home}/.cache/aux:/tmp/.cache" in command and "--rm" in command
    assert flag(command, "--revision") == flag(command, "--tokenizer-revision")


def test_other_profile_gets_its_own_container_name(docker: FakeDocker) -> None:
    command = make_launcher(docker).command(resolve(CONFIG, "embed", "fast"))
    assert flag(command, "--name") == "aie-local-llm-nemotron-embed-fast"
    assert f"{PROFILE_LABEL}=fast" in command
    sizes = command[command.index("--cudagraph-capture-sizes") + 1 :]
    assert sizes[:6] == ["1", "2", "4", "8", "16", "24"] and sizes[-1] == "32768"


@pytest.mark.parametrize("service", ["embed", "rerank"])
def test_text_only_turns_off_images(docker: FakeDocker, service: str) -> None:
    server = resolve(CONFIG, service, "reference", text_only=True)
    command = make_launcher(docker).command(server)
    assert flag(command, "--limit-mm-per-prompt") == '{"image":0}'
    assert command.count("--limit-mm-per-prompt") == 1 and "--compilation-config" not in command


def test_parser_command_has_the_draft_and_code_revision(docker: FakeDocker) -> None:
    command = make_launcher(docker).command(resolve(CONFIG, "parse"))
    assert flag(command, "--code-revision") == PARSE_REVISION
    assert json.loads(flag(command, "--speculative-config")) == {
        "method": "dflash",
        "model": "/hf-cache/hub/models--nvidia--Nemotron-3.5-Parse/snapshots/"
        f"{PARSE_REVISION}/dflash2",
        "num_speculative_tokens": 16,
    }
    off = resolve(CONFIG, "parse", env={"NEMOTRON_PARSE_DRAFT_TOKENS": "0"})
    assert "--speculative-config" not in make_launcher(docker).command(off)


# --------------------------------------------------------------------------------------------
# up, wait, down, status
# --------------------------------------------------------------------------------------------


def test_up_pulls_only_a_missing_image(docker: FakeDocker) -> None:
    make_launcher(docker).up(resolve(CONFIG, "embed"))
    assert not any(c[0] == "pull" for c in docker.calls)
    docker.images_present = False
    make_launcher(docker).up(resolve(CONFIG, "embed", "fast"))
    assert any(c[0] == "pull" for c in docker.calls)


def test_rerank_template_is_kept_per_model_and_revision(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    server = resolve(CONFIG, "rerank")
    launcher.up(server)
    name = flag(docker.server_calls()[0], "--chat-template")
    assert name == f"/templates/{launcher.template_name(server)}" and str(server.revision) in name

    def generated() -> int:
        return sum("--entrypoint" in c for c in docker.calls)

    launcher.down()
    launcher.up(server)
    assert generated() == 1  # cached
    launcher.down()
    launcher.up(resolve(CONFIG, "rerank", env={"NEMOTRON_RERANK_MODEL": "org/other"}))
    launcher.down()
    launcher.up(resolve(CONFIG, "rerank", env={"NEMOTRON_RERANK_MODEL": "org/other"}))
    assert generated() == 3  # without a revision, every start


def test_missing_draft_is_downloaded_before_the_server_starts(docker: FakeDocker) -> None:
    make_launcher(docker).up(resolve(CONFIG, "parse"))
    kinds = [c[0] for c in docker.calls if c[0] == "run"]
    assert len(kinds) == 2 and docker.calls.index(docker.server_calls()[0]) > 0
    download = next(c for c in docker.calls if "--entrypoint" in c)
    assert download[-2:] == ["nvidia/Nemotron-3.5-Parse", PARSE_REVISION]


def test_cached_draft_is_not_downloaded(docker: FakeDocker) -> None:
    cache_draft(docker.home, str(PARSE_REVISION))
    make_launcher(docker).up(resolve(CONFIG, "parse"))
    assert not any("--entrypoint" in c for c in docker.calls)


def test_model_without_a_draft_is_reported(docker: FakeDocker) -> None:
    docker.has_draft = False
    with pytest.raises(LauncherError, match="DRAFT_TOKENS=0"):
        make_launcher(docker).up(resolve(CONFIG, "parse"))
    assert not docker.server_calls()


def test_up_refuses_a_taken_name_or_port(docker: FakeDocker) -> None:
    server = resolve(CONFIG, "embed")
    with pytest.raises(LauncherError, match="port 8010 is in use"):
        make_launcher(docker, in_use=lambda port: True).up(server)
    make_launcher(docker).up(server)
    with pytest.raises(LauncherError, match="already exists"):
        make_launcher(docker).up(server)


def test_up_stops_a_container_published_beyond_loopback(docker: FakeDocker) -> None:
    docker.publish = "0.0.0.0"
    with pytest.raises(LauncherError, match="beyond loopback"):
        make_launcher(docker).up(resolve(CONFIG, "embed"))
    assert not docker.containers


def test_wait_reports_the_log_of_a_server_that_exits(docker: FakeDocker) -> None:
    def not_ready(*_: Any) -> float:
        raise TimeoutError

    launcher = make_launcher(docker, ready=not_ready)
    launcher.up(resolve(CONFIG, "embed"))
    docker.exit_on_logs, docker.log = True, "ValueError: not enough memory\n"
    with pytest.raises(LauncherError, match="not enough memory"):
        launcher.wait("aie-local-llm-nemotron-embed", 8010)


def test_wait_times_out_and_leaves_the_server(docker: FakeDocker) -> None:
    def not_ready(*_: Any) -> float:
        raise TimeoutError

    launcher = make_launcher(docker, ready=not_ready)
    launcher.up(resolve(CONFIG, "embed"))
    with pytest.raises(LauncherError, match="still starting"):
        launcher.wait("aie-local-llm-nemotron-embed", 8010, timeout_s=0)
    assert docker.containers


def test_down_stops_only_labelled_containers(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up(resolve(CONFIG, "embed"))
    launcher.up(resolve(CONFIG, "embed", "fast", port=8110))
    launcher.up(resolve(CONFIG, "rerank"))
    docker.containers["someone-elses"] = {"port": "1"}
    assert launcher.down("embed", "fast") == ["aie-local-llm-nemotron-embed-fast"]
    assert launcher.down() == ["aie-local-llm-nemotron-embed", "aie-local-llm-nemotron-rerank"]
    assert list(docker.containers) == ["someone-elses"]


def test_status_shows_model_address_and_memory(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = make_launcher(docker)
    assert "No auxiliary" in launcher.status()[0]
    launcher.up(resolve(CONFIG, "embed"))
    monkeypatch.setattr("app.aux_models.launcher.gpu_memory_mib", lambda name: 1234)
    monkeypatch.setattr(Launcher, "_healthy", lambda self, address: True)
    row = launcher.status()[1]
    for part in ("Embed-8B-BF16", "127.0.0.1:8010", "ready", "1234 MiB"):
        assert part in row


# --------------------------------------------------------------------------------------------
# A service that runs alone
# --------------------------------------------------------------------------------------------


def chat_server(sha_of: bytes = b"vocabulary") -> Server:
    """The chat service, with its vocabulary file swapped for a small stand-in."""
    wanted = CacheFile(
        path="tiktoken/vocab",
        url="https://example.invalid/vocab",
        sha256=hashlib.sha256(sha_of).hexdigest(),
    )
    return dataclasses.replace(resolve(CONFIG, "chat"), files=(wanted,))


def test_chat_command_has_the_profile_settings(docker: FakeDocker) -> None:
    command = make_launcher(docker).command(resolve(CONFIG, "chat"))
    assert flag(command, "--name") == "aie-local-llm-vllm"
    assert flag(command, "-p") == "127.0.0.1:8000:8000"
    assert flag(command, "--gpu-memory-utilization") == "0.7"
    assert flag(command, "--max-model-len") == "32768"
    assert flag(command, "--reasoning-parser") == "openai_gptoss"
    assert "TIKTOKEN_ENCODINGS_BASE=/tmp/.cache/tiktoken" in command
    assert flag(command, "--revision") == CONFIG.services["chat"].profiles["gpt-oss-120b"].revision
    assert "HF_HUB_OFFLINE=1" in command


def test_the_lighter_chat_profile_runs_alone_under_its_own_name(docker: FakeDocker) -> None:
    server = resolve(CONFIG, "chat", "gemma-4-26b")
    command = make_launcher(docker).command(server)
    assert server.exclusive
    assert flag(command, "--name") == "aie-local-llm-vllm-gemma-4-26b"
    assert flag(command, "-p") == "127.0.0.1:8000:8000"
    assert flag(command, "--reasoning-parser") == "gemma4"
    assert flag(command, "--tool-call-parser") == "gemma4"
    assert flag(command, "--gpu-memory-utilization") == "0.7"
    # Nothing of the default profile carries over.
    assert not any(part.startswith(("TIKTOKEN", "HF_HUB_OFFLINE")) for part in command)


def test_the_long_context_chat_profile_starts_with_thinking_off(docker: FakeDocker) -> None:
    server = resolve(CONFIG, "chat", "qwen3.8-27b")
    command = make_launcher(docker).command(server)
    assert server.exclusive
    assert flag(command, "--name") == "aie-local-llm-vllm-qwen3.8-27b"
    assert flag(command, "-p") == "127.0.0.1:8000:8000"
    assert flag(command, "--reasoning-parser") == "qwen3"
    assert flag(command, "--default-chat-template-kwargs") == '{"enable_thinking":false}'
    assert flag(command, "--tool-call-parser") == "qwen3_coder"
    assert "--language-model-only" in command
    assert not any(part.startswith(("TIKTOKEN", "HF_HUB_OFFLINE")) for part in command)


def test_model_is_downloaded_without_the_skipped_paths_before_an_offline_start(
    docker: FakeDocker,
) -> None:
    make_launcher(docker).up(chat_server())
    download = next(c for c in docker.calls if "original/*" in c)
    assert download[-4:] == [
        "openai/gpt-oss-120b",
        str(chat_server().revision),
        "original/*",
        "metal/*",
    ]
    assert docker.calls.index(download) < docker.calls.index(docker.server_calls()[0])


@pytest.mark.parametrize("missing", ["", "model-2.safetensors", "tokenizer.json"])
def test_only_an_incomplete_model_is_downloaded(docker: FakeDocker, missing: str) -> None:
    revision = str(chat_server().revision)
    cache_model(docker.home, "openai--gpt-oss-120b", revision, missing=missing)
    make_launcher(docker).up(chat_server())
    assert any("original/*" in c for c in docker.calls) == bool(missing)


def test_a_download_that_leaves_the_model_incomplete_stops_the_start(docker: FakeDocker) -> None:
    docker.has_model = False
    with pytest.raises(LauncherError, match="incomplete"):
        make_launcher(docker).up(chat_server())
    assert not docker.server_calls()


def test_chat_overrides_use_their_own_prefix() -> None:
    env = {"CHAT_GPU_MEMORY_UTILIZATION": "0.6", "NEMOTRON_CHAT_PORT": "9999"}
    server = resolve(CONFIG, "chat", env=env)
    assert server.gpu_memory_utilization == "0.6" and server.port == 8000
    other = resolve(CONFIG, "chat", env={"CHAT_MODEL": "org/other"})
    assert not other.env and not other.files and "--reasoning-parser" not in other.flags
    named = resolve(CONFIG, "chat", "gpt-oss-120b", env={"CHAT_MODEL": "org/other"})
    assert named.ignored == ("CHAT_MODEL",)


def test_exclusive_service_refuses_and_names_what_to_stop(
    docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.aux_models.launcher.gpu_memory_mib", lambda name: 17107)
    make_launcher(docker).up(resolve(CONFIG, "embed"))
    started = len(docker.server_calls())
    launcher = make_launcher(docker, memory=lambda: (84.0, 121.7))
    with pytest.raises(LauncherError) as refused:
        launcher.up(chat_server())
    message = str(refused.value)
    assert "needs 85 GiB" in message and "84 GiB are available" in message
    assert "aie-local-llm-nemotron-embed (17107 MiB)" in message and "stop.sh" in message
    assert len(docker.server_calls()) == started


def test_exclusive_service_with_nothing_of_ours_running(docker: FakeDocker) -> None:
    launcher = make_launcher(docker, memory=lambda: (10.0, 121.7))
    with pytest.raises(LauncherError, match="No container of this project"):
        launcher.up(chat_server())


def test_other_services_do_not_check_memory_or_go_offline(docker: FakeDocker) -> None:
    make_launcher(docker, memory=lambda: (0.0, 121.7)).up(resolve(CONFIG, "embed"))
    assert "HF_HUB_OFFLINE=1" not in docker.server_calls()[0]


def test_cache_file_is_downloaded_once_and_checked(docker: FakeDocker) -> None:
    fetched: list[str] = []

    def download(url: str) -> bytes:
        fetched.append(url)
        return b"vocabulary"

    launcher = make_launcher(docker, download=download)
    launcher.up(chat_server())
    target = docker.home / ".cache/aux/tiktoken/vocab"
    assert target.read_bytes() == b"vocabulary"
    launcher.down()
    launcher.up(chat_server())
    assert len(fetched) == 1
    launcher.down()
    target.write_bytes(b"damaged")
    launcher.up(chat_server())
    assert len(fetched) == 2 and target.read_bytes() == b"vocabulary"


def test_cache_file_with_the_wrong_checksum_stops_the_start(docker: FakeDocker) -> None:
    with pytest.raises(LauncherError, match="checksum"):
        make_launcher(docker).up(chat_server(sha_of=b"something else"))
    assert not docker.server_calls()
    assert not (docker.home / ".cache/aux/tiktoken/vocab").exists()


@pytest.mark.parametrize("path", ["/etc/x", "../x", "a/../../x"])
def test_cache_file_stays_inside_the_cache(path: str) -> None:
    with pytest.raises(ValueError, match="inside the cache"):
        CacheFile(path=path, url="https://example.invalid/x", sha256="0" * 64)


def test_up_all_leaves_out_the_service_that_runs_alone(
    docker: FakeDocker, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["up", "all", "--dry-run"], make_launcher(docker)) == 0
    out = capsys.readouterr().out
    assert out.count("docker run -d") == 3 and "gpt-oss" not in out
    assert main(["up", "all", "--profile", "gpt-oss-120b"], make_launcher(docker)) == 1
    assert main(["up", "chat", "--dry-run"], make_launcher(docker)) == 0
    assert "openai/gpt-oss-120b" in capsys.readouterr().out


def test_down_stops_the_chat_server_by_name(docker: FakeDocker) -> None:
    launcher = make_launcher(docker)
    launcher.up(chat_server())
    assert main(["down", "chat"], launcher) == 0
    assert not docker.containers


# --------------------------------------------------------------------------------------------
# Command line, wrappers and the stop script
# --------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("NEMOTRON_", "CHAT_")):
            monkeypatch.delenv(name)


def test_cli_dry_run_runs_nothing(docker: FakeDocker, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["up", "all", "--profile", "fast", "--dry-run"], make_launcher(docker)) == 0
    out = capsys.readouterr().out
    assert not docker.calls
    assert "parse has no profile 'fast'" in out and out.count("docker run -d") == 3


@pytest.mark.parametrize(("key", "value"), MODEL_VARIABLES)
def test_cli_names_each_ignored_variable(
    docker: FakeDocker,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
) -> None:
    monkeypatch.setenv(f"NEMOTRON_EMBED_{key}", value.format("Embed"))
    argv = ["up", "embed", "--profile", "quality", "--dry-run"]
    assert main(argv, make_launcher(docker)) == 0
    out, err = capsys.readouterr()
    assert f"NEMOTRON_EMBED_{key} is ignored: --profile quality was given" in err
    assert "Embed-8B-NVFP4 --served-model-name" in out


@pytest.mark.parametrize(
    ("key", "value", "model", "revision"),
    [
        ("MODEL", "nvidia/Nemotron-3.5-Parse", "nvidia/Nemotron-3.5-Parse", PARSE_REVISION),
        ("MODEL", "org/other", "org/other", None),
        ("REVISION", "abc", "nvidia/Nemotron-3.5-Parse", "abc"),
    ],
)
def test_cli_up_all_keeps_variables_of_a_service_without_the_profile(
    docker: FakeDocker,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
    model: str,
    revision: str | None,
) -> None:
    monkeypatch.setenv(f"NEMOTRON_PARSE_{key}", value)
    monkeypatch.setenv("NEMOTRON_PARSE_DRAFT_TOKENS", "0")
    argv = ["up", "all", "--profile", "fast", "--dry-run"]
    assert main(argv, make_launcher(docker)) == 0
    out, err = capsys.readouterr()
    parse = next(line.split() for line in out.splitlines() if "nemotron-parse " in line)
    assert flag(parse, "--served-model-name") == model and "ignored" not in err
    if revision:
        assert flag(parse, "--revision") == revision
    else:
        assert "--revision" not in parse


def test_cli_up_wait_status_down(docker: FakeDocker, capsys: pytest.CaptureFixture[str]) -> None:
    lines: list[str] = []
    launcher = make_launcher(docker, echo=lines.append)
    assert main(["up", "all"], launcher) == 0
    assert len(docker.containers) == 3 and sum("is ready" in line for line in lines) == 3
    assert main(["wait", "embed"], launcher) == 0
    assert main(["down", "all"], launcher) == 0
    assert not docker.containers
    assert main(["down", "all"], launcher) == 0
    assert "Nothing to stop." in capsys.readouterr().out
    assert main(["wait", "all"], launcher) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["up", "embed", "--profile", "nope"],
        ["up", "all", "--profile", "nope"],
        ["up", "all", "--port", "9000"],
        ["up", "parse", "--text-only"],
    ],
)
def test_cli_reports_mistakes(docker: FakeDocker, argv: list[str]) -> None:
    assert main(argv, make_launcher(docker)) == 1
    assert not docker.calls


def test_cli_lists_profiles(docker: FakeDocker, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profiles"], make_launcher(docker)) == 0
    assert "fast-bf16" in capsys.readouterr().out


def fake_program(tmp_path: Path, name: str, script: str) -> dict[str, str]:
    program = tmp_path / "bin" / name
    program.parent.mkdir(exist_ok=True)
    program.write_text(f"#!/bin/bash\n{script}")
    program.chmod(0o755)
    return {"PATH": f"{program.parent}:{os.environ['PATH']}", "HOME": str(tmp_path)}


@pytest.mark.parametrize("service", ["embed", "rerank", "parse"])
def test_run_sh_calls_the_launcher(tmp_path: Path, service: str) -> None:
    env = fake_program(tmp_path, "uv", 'echo "$PWD" "$@"\n')
    out = subprocess.run(
        ["bash", str(REPO / f"docker/nemotron-{service}/run.sh"), "--profile", "x"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        check=True,
    ).stdout.split()
    assert out == [
        str(REPO),
        "run",
        "python",
        "-m",
        "app.aux_models",
        "up",
        service,
        "--profile",
        "x",
    ]


def test_stop_script_also_stops_labelled_containers(tmp_path: Path) -> None:
    log = tmp_path / "stopped"
    script = (
        'if [[ "$*" == *label=aie-local-llm.aux* ]]; then echo aux-fast; fi\n'
        f'if [ "$1" = stop ]; then echo "$2" >> {log}; fi\n'
    )
    subprocess.run(
        ["bash", str(REPO / "docker/stop.sh")],
        env=fake_program(tmp_path, "docker", script),
        check=True,
        capture_output=True,
    )
    assert log.read_text().split() == ["aux-fast"]
