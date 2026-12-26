"""The parser's launch script, run against a stand-in ``docker`` that only records its arguments."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "docker/nemotron-parse/run.sh"
SNAPSHOT = ".cache/huggingface/hub/models--nvidia--Nemotron-3.5-Parse"

FAKE_DOCKER = """#!/bin/bash
printf '%s\\n' "$@" >> "$FAKE_LOG"
printf -- '--end--\\n' >> "$FAKE_LOG"
if [[ "$*" == *snapshot_download* ]]; then
  mkdir -p "$FAKE_REPO/refs" "$FAKE_REPO/snapshots/fetched/dflash2"
  printf fetched > "$FAKE_REPO/refs/main"
  : > "$FAKE_REPO/snapshots/fetched/dflash2/model.safetensors"
fi
"""


def cache_model(home: Path, revision: str = "abc") -> None:
    repo = home / SNAPSHOT
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(revision)
    (repo / "snapshots" / revision / "dflash2").mkdir(parents=True)
    (repo / "snapshots" / revision / "dflash2" / "model.safetensors").touch()


def launch(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    # A copy outside the repository, so that no local .env file is read.
    script = tmp_path / "repo/docker/nemotron-parse/run.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(SCRIPT, script)
    fake = tmp_path / "bin/docker"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(FAKE_DOCKER)
    fake.chmod(0o755)
    log = tmp_path / "docker.log"
    log.unlink(missing_ok=True)
    home = tmp_path / "home"
    proc = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{fake.parent}:{os.environ['PATH']}",
            "HOME": str(home),
            "FAKE_LOG": str(log),
            "FAKE_REPO": str(home / SNAPSHOT),
            **env,
        },
    )
    calls = log.read_text().split("--end--\n") if log.exists() else []
    return proc, [c.splitlines() for c in calls if c]


def server_call(calls: list[list[str]]) -> list[str]:
    return next(c for c in calls if c[:2] == ["run", "-d"])


def flag(call: list[str], name: str) -> str:
    return call[call.index(name) + 1]


def test_draft_model_is_on_by_default(tmp_path: Path) -> None:
    cache_model(tmp_path / "home")
    proc, calls = launch(tmp_path)
    assert proc.returncode == 0, proc.stderr
    server = server_call(calls)
    assert flag(server, "--gpu-memory-utilization") == "0.04"
    assert json.loads(flag(server, "--speculative-config")) == {
        "method": "dflash",
        "model": "/hf-cache/hub/models--nvidia--Nemotron-3.5-Parse/snapshots/abc/dflash2",
        "num_speculative_tokens": 16,
    }
    assert flag(server, "-p") == "127.0.0.1:8012:8000"
    assert not any("snapshot_download" in " ".join(c) for c in calls)


def test_draft_model_can_be_turned_off(tmp_path: Path) -> None:
    proc, calls = launch(tmp_path, NEMOTRON_PARSE_DRAFT_TOKENS="0")
    assert proc.returncode == 0, proc.stderr
    assert "--speculative-config" not in server_call(calls)
    assert "" not in server_call(calls)


def test_missing_model_is_downloaded_before_the_server_starts(tmp_path: Path) -> None:
    proc, calls = launch(tmp_path, NEMOTRON_PARSE_DRAFT_TOKENS="24")
    assert proc.returncode == 0, proc.stderr
    kinds = [c[0] if "snapshot_download" not in " ".join(c) else "download" for c in calls]
    assert kinds.index("download") < kinds.index("run")
    config = json.loads(flag(server_call(calls), "--speculative-config"))
    assert config["model"].endswith("/snapshots/fetched/dflash2")
    assert config["num_speculative_tokens"] == 24


@pytest.mark.parametrize("value", ["33", "-1", "many"])
def test_invalid_draft_length_stops_before_docker(tmp_path: Path, value: str) -> None:
    proc, calls = launch(tmp_path, NEMOTRON_PARSE_DRAFT_TOKENS=value)
    assert proc.returncode == 1 and "from 0 to 32" in proc.stderr
    assert calls == []
