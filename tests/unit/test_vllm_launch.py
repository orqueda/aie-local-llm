"""The chat engine's default settings, checked with a stand-in ``docker``."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).parents[2]


@pytest.mark.parametrize(("override", "fraction"), [(None, "0.3"), ("0.45", "0.45")])
def test_run_sh_memory_fraction(tmp_path: Path, override: str | None, fraction: str) -> None:
    env = {"VLLM_GPU_MEMORY_UTILIZATION": override} if override else {}
    out = run_sh(tmp_path, env)
    assert out[out.index("--gpu-memory-utilization") + 1] == fraction


def test_run_sh_serves_the_model_the_gateway_asks_for(tmp_path: Path) -> None:
    engines = yaml.safe_load((REPO / "config/engines.yaml").read_text())["engines"]
    [enabled] = [e["model"] for e in engines if e["name"] == "vllm" and e["enabled"]]
    out = run_sh(tmp_path, {})
    assert out[out.index("--served-model-name") + 1] == enabled


@pytest.mark.parametrize(("model", "thinking_off"), [(None, True), ("example/other-model", False)])
def test_run_sh_turns_thinking_off_for_the_default_model_only(
    tmp_path: Path, model: str | None, thinking_off: bool
) -> None:
    out = run_sh(tmp_path, {"VLLM_MODEL": model} if model else {})
    assert ("--reasoning-parser" in out) is thinking_off
    assert ('{"enable_thinking":false}' in out) is thinking_off


def test_run_sh_extra_args_come_after_the_defaults(tmp_path: Path) -> None:
    on = '{"enable_thinking":true}'
    out = run_sh(tmp_path, {"VLLM_EXTRA_ARGS": f"--default-chat-template-kwargs {on}"})
    assert out.index(on) > out.index('{"enable_thinking":false}')


def run_sh(tmp_path: Path, overrides: dict[str, str]) -> list[str]:
    """The arguments ``docker run`` gets from the script."""
    # A copy of the script, so that no .env beside the repository is loaded.
    script = tmp_path / "docker/vllm/run.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(REPO / "docker/vllm/run.sh", script)
    docker = tmp_path / "bin/docker"
    docker.parent.mkdir()
    docker.write_text('#!/bin/bash\nif [ "$1" = run ]; then printf "%s\\n" "$@"; fi\n')
    docker.chmod(0o755)
    env = {"PATH": f"{docker.parent}:{os.environ['PATH']}", "HOME": str(tmp_path), **overrides}
    return subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, check=True
    ).stdout.splitlines()


def test_compose_has_the_same_default() -> None:
    compose = yaml.safe_load((REPO / "docker/docker-compose.yml").read_text())
    command = compose["services"]["vllm"]["command"]
    value = command[command.index("--gpu-memory-utilization") + 1]
    assert value == "${VLLM_GPU_MEMORY_UTILIZATION:-0.3}"
