from collections.abc import Sequence
from dataclasses import dataclass

from app.core.catalogue import Catalogue, ModelEntry
from app.services.engines.base import Engine
from app.services.engines.errors import EngineNotFoundError, EngineNotRunningError
from app.services.engines.health import Prober
from app.services.engines.openai_compatible import OpenAICompatibleEngine


@dataclass(frozen=True)
class Target:
    """One model server the gateway knows of."""

    name: str
    role: str
    model: str
    url: str
    probe_url: str
    engine: Engine | None = None
    """Set for chat models; the others are called directly by their clients."""


def _probe_url(entry: ModelEntry) -> str:
    # A server run elsewhere may have no /health; the model list is part of the API.
    if not entry.launchable:
        return f"{entry.url}/models"
    return f"http://127.0.0.1:{entry.port}/health"


class EngineRegistry:
    def __init__(self, targets: Sequence[Target], prober: Prober) -> None:
        self._targets = list(targets)
        self._prober = prober

    @classmethod
    def from_catalogue(cls, catalogue: Catalogue, prober: Prober | None = None) -> "EngineRegistry":
        targets = []
        for name, entry in catalogue.models.items():
            engine = None
            if entry.role == "chat":
                engine = OpenAICompatibleEngine(
                    name=name, base_url=entry.url, model=entry.served_model
                )
            targets.append(
                Target(name, entry.role, entry.served_model, entry.url, _probe_url(entry), engine)
            )
        return cls(targets, prober or Prober())

    def running(self, role: str) -> list[Target]:
        """The models of one role that answer now, in the catalogue's order."""
        targets = [t for t in self._targets if t.role == role]
        alive = self._prober.alive([t.probe_url for t in targets])
        return [t for t, up in zip(targets, alive, strict=True) if up]

    def resolve(self, requested: str) -> Engine:
        """The chat engine for a request's ``model``: an entry's name, or a model id."""
        chat = [t for t in self._targets if t.engine is not None]
        matches = [t for t in chat if t.name == requested] or [
            t for t in chat if t.model == requested
        ]
        if not matches:
            raise EngineNotFoundError(f"No chat model named '{requested}'")
        alive = self._prober.alive([t.probe_url for t in matches])
        for target, up in zip(matches, alive, strict=True):
            if up:
                assert target.engine is not None
                return target.engine
        raise EngineNotRunningError(matches[0].name)
