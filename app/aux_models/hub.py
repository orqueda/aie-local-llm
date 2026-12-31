"""Downloads from the Hugging Face Hub into the cache that the model containers read.

``HF_TOKEN``, if set, is read by the library itself. The library is built on ``httpx2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx2
from huggingface_hub import hf_hub_download, snapshot_download, try_to_load_from_cache
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError
from huggingface_hub.utils.tqdm import (
    are_progress_bars_disabled,
    disable_progress_bars,
    enable_progress_bars,
)

# Files a server may look for that a repository need not have. Without a network, a loader cannot
# tell a file the repository lacks from one that was never downloaded, unless the cache records
# that it does not exist.
OPTIONAL_FILES = (
    "adapter_config.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tekken.json",
    "tokenizer.model",
    "video_preprocessor_config.json",
)


@dataclass(frozen=True)
class Repo:
    """A repository to download, or the part of it that a server needs."""

    name: str
    revision: str | None = None
    """``None`` follows the default branch."""
    only: tuple[str, ...] = ()
    skip: tuple[str, ...] = ()


class HubError(RuntimeError):
    """A download or a lookup failed."""


class Hub(Protocol):
    def to_download(self, repo: Repo) -> int:
        """Bytes that are not in the cache yet."""
        ...

    def download(self, repo: Repo) -> None: ...


class HuggingFaceHub:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    def to_download(self, repo: Repo) -> int:
        quiet = are_progress_bars_disabled()
        disable_progress_bars()  # a lookup transfers nothing worth a bar
        try:
            files = snapshot_download(
                repo.name,
                revision=repo.revision,
                cache_dir=self.cache_dir,
                allow_patterns=list(repo.only) or None,
                ignore_patterns=list(repo.skip) or None,
                dry_run=True,
            )
        except (HfHubHTTPError, httpx2.HTTPError, OSError, ValueError) as exc:
            raise HubError(f"could not look up {repo.name}: {exc}") from exc
        finally:
            if not quiet:
                enable_progress_bars()
        assert not isinstance(files, str)  # a dry run lists the files
        return sum(f.file_size or 0 for f in files if f.will_download)

    def download(self, repo: Repo) -> None:
        try:
            path = snapshot_download(
                repo.name,
                revision=repo.revision,
                cache_dir=self.cache_dir,
                allow_patterns=list(repo.only) or None,
                ignore_patterns=list(repo.skip) or None,
            )
            assert isinstance(path, str)
            if not repo.only:
                self._record_absent(repo.name, Path(path).name)
        except (HfHubHTTPError, httpx2.HTTPError, OSError, ValueError) as exc:
            raise HubError(f"could not download {repo.name}: {exc}") from exc

    def _record_absent(self, name: str, commit: str) -> None:
        for filename in OPTIONAL_FILES:
            known = try_to_load_from_cache(
                name, filename, cache_dir=self.cache_dir, revision=commit
            )
            if known is not None:  # downloaded, or already recorded as absent
                continue
            try:
                hf_hub_download(name, filename, revision=commit, cache_dir=self.cache_dir)
            except RemoteEntryNotFoundError:
                pass  # the library records it
