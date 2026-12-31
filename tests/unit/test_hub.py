"""Downloads from the Hub, with the library's calls replaced: nothing reaches the network."""

from pathlib import Path
from typing import Any

import httpx2
import pytest
from huggingface_hub import DryRunFileInfo
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

from app.aux_models import hub
from app.aux_models.hub import HubError, HuggingFaceHub, Repo

COMMIT = "a" * 40


class FakeLibrary:
    """The three calls ``hub`` makes. The repository holds ``in_repo``."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.snapshot = cache_dir / "snapshots" / COMMIT
        self.in_repo = {"config.json", "model.safetensors"}
        self.absent: set[str] = set()
        self.asked: list[str] = []
        self.options: dict[str, Any] = {}

    def snapshot_download(self, name: str, **options: Any) -> str | list[DryRunFileInfo]:
        self.options = options
        if options.get("dry_run"):
            return [
                DryRunFileInfo(COMMIT, size, path, path, size is None, size is not None)
                for path, size in (("config.json", None), ("model.safetensors", 1000), ("b", 24))
            ]
        self.snapshot.mkdir(parents=True, exist_ok=True)
        for filename in self.in_repo:
            (self.snapshot / filename).touch()
        return str(self.snapshot)

    def try_to_load_from_cache(self, name: str, filename: str, **_: Any) -> object:
        if filename in self.absent:
            return object()  # the library's mark for a file known not to exist
        path = self.snapshot / filename
        return str(path) if path.is_file() else None

    def hf_hub_download(self, name: str, filename: str, **_: Any) -> str:
        self.asked.append(filename)
        self.absent.add(filename)
        request = httpx2.Request("HEAD", "https://example.invalid")
        response = httpx2.Response(404, request=request)
        raise RemoteEntryNotFoundError("no such file", response=response)


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeLibrary:
    fake = FakeLibrary(tmp_path)
    for name in ("snapshot_download", "try_to_load_from_cache", "hf_hub_download"):
        monkeypatch.setattr(hub, name, getattr(fake, name))
    return fake


def test_what_is_left_to_download_is_counted(library: FakeLibrary) -> None:
    repo = Repo("org/model", COMMIT, skip=("original/*",))
    assert HuggingFaceHub(library.cache_dir).to_download(repo) == 1024
    assert library.options["dry_run"] and library.options["ignore_patterns"] == ["original/*"]
    assert library.options["allow_patterns"] is None


def test_files_a_repository_lacks_are_recorded_once(library: FakeLibrary) -> None:
    cache = HuggingFaceHub(library.cache_dir)
    cache.download(Repo("org/model", COMMIT))
    assert "config.json" not in library.asked  # it was downloaded
    assert {"generation_config.json", "chat_template.jinja"} <= set(library.asked)
    assert library.options["cache_dir"] == library.cache_dir

    library.asked.clear()
    cache.download(Repo("org/model", COMMIT))
    assert not library.asked


def test_part_of_a_repository_records_nothing(library: FakeLibrary) -> None:
    HuggingFaceHub(library.cache_dir).download(Repo("org/model", only=("x.gguf",)))
    assert library.options["allow_patterns"] == ["x.gguf"] and not library.asked


def test_a_lookup_that_cannot_reach_the_hub_is_not_taken_as_absent(
    library: FakeLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(*_: Any, **__: Any) -> str:
        raise LocalEntryNotFoundError("no connection")

    monkeypatch.setattr(hub, "hf_hub_download", unreachable)
    with pytest.raises(HubError, match="could not download org/model: no connection"):
        HuggingFaceHub(library.cache_dir).download(Repo("org/model", COMMIT))


@pytest.mark.parametrize("method", ["to_download", "download"])
@pytest.mark.parametrize("error", [OSError("disk full"), httpx2.ConnectError("refused")])
def test_a_failed_download_is_reported(
    library: FakeLibrary, monkeypatch: pytest.MonkeyPatch, method: str, error: Exception
) -> None:
    def fails(*_: Any, **__: Any) -> str:
        raise error

    monkeypatch.setattr(hub, "snapshot_download", fails)
    with pytest.raises(HubError, match=f"org/model: {error}"):
        getattr(HuggingFaceHub(library.cache_dir), method)(Repo("org/model"))
