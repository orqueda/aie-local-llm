"""The chat engine's default memory fraction, checked with a stand-in ``docker``."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).parents[2]


@pytest.mark.parametrize(("override", "fraction"), [(None, "0.3"), ("0.45", "0.45")])
def test_run_sh_memory_fraction(tmp_path: Path, override: str | None, fraction: str) -> None:
    # A copy of the script, so that no .env beside the repository is loaded.
    script = tmp_path / "docker/vllm/run.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(REPO / "docker/vllm/run.sh", script)
    docker = tmp_path / "bin/docker"
    docker.parent.mkdir()
    docker.write_text('#!/bin/bash\nif [ "$1" = run ]; then printf "%s\\n" "$@"; fi\n')
    docker.chmod(0o755)
    env = {"PATH": f"{docker.parent}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    if override:
        env["VLLM_GPU_MEMORY_UTILIZATION"] = override
    out = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert out[out.index("--gpu-memory-utilization") + 1] == fraction


def test_compose_has_the_same_default() -> None:
    compose = yaml.safe_load((REPO / "docker/docker-compose.yml").read_text())
    command = compose["services"]["vllm"]["command"]
    value = command[command.index("--gpu-memory-utilization") + 1]
    assert value == "${VLLM_GPU_MEMORY_UTILIZATION:-0.3}"
