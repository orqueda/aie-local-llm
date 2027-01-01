"""The Compose file of every catalogue entry, against the expected one under ``expected_compose/``.

A change to what would run shows as a difference in these files. After an intended change, write
them again and read the difference:

    UPDATE_EXPECTED=1 uv run pytest tests/unit/test_compose.py
"""

import getpass
import os
import tempfile
from pathlib import Path

import pytest

from app.aux_models.config import resolve
from app.aux_models.launcher import Launcher
from app.aux_models.memory import HostMemory
from app.core.catalogue import get_catalogue

EXPECTED = Path(__file__).parent / "expected_compose"
CATALOGUE = get_catalogue()
UPDATE = bool(os.environ.get("UPDATE_EXPECTED"))


def render(name: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """The entry's file on a made-up machine, so that it is the same everywhere."""
    monkeypatch.setattr(os, "getuid", lambda: 1000)
    monkeypatch.setattr(os, "getgid", lambda: 1000)
    monkeypatch.setattr(getpass, "getuser", lambda: "user")
    entry = CATALOGUE.models[name]
    with tempfile.TemporaryDirectory(prefix="aie-", dir="/tmp") as directory:
        home = Path(directory).resolve()
        if entry.gguf:
            repo = f"models--{entry.model.replace('/', '--')}"
            snapshot = home / f".cache/huggingface/hub/{repo}/snapshots/{entry.revision}"
            snapshot.mkdir(parents=True)
            (snapshot / entry.gguf).touch()
        launcher = Launcher(
            "~/.cache/aie-local-llm",
            home=home,
            template_dir=home / "chat-templates",
            memory=lambda: HostMemory(115.0, 121.69),
        )
        return launcher.render(resolve(CATALOGUE, name)).replace(str(home), "/home/user")


@pytest.mark.parametrize("name", list(CATALOGUE.models))
def test_the_compose_file_is_the_expected_one(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = EXPECTED / f"{name}.yaml"
    text = render(name, monkeypatch)
    if UPDATE:
        path.write_text(text)
    assert path.is_file(), f"no expected file; see {__name__}"
    assert text == path.read_text()


def test_there_is_no_expected_file_for_a_model_that_is_gone() -> None:
    assert {p.stem for p in EXPECTED.glob("*.yaml")} == set(CATALOGUE.models)
