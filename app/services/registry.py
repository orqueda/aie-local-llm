"""The names a request can use, the model server behind each, and whether it answers."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from app.aux_models.launcher import Launcher, LauncherError
from app.core.catalogue import Catalogue, ModelEntry
from app.services.errors import BadRequest, ModelNotRunning, UnknownModel
from app.services.health import Prober

Status = Literal["running", "starting", "stopped"]


@dataclass(frozen=True)
class Model:
    """One catalogue entry as the gateway sees it."""

    name: str
    role: str
    model: str
    """The id sent to the model server."""
    url: str
    probe_url: str
    runtime: str | None = None
    default_params: dict[str, Any] = field(default_factory=dict)
    input_format: str | None = None
    memory: dict[str, float] | None = None
    auto_start: bool = False
    fallbacks: tuple[str, ...] = ()


@dataclass(frozen=True)
class Resolved:
    model: Model
    default_params: dict[str, Any]


@dataclass(frozen=True)
class Listed:
    """A name a client can use: an alias, or an entry's own."""

    name: str
    model: Model
    status: Status


def _probe_url(entry: ModelEntry) -> str:
    # A server run elsewhere may have no /health, and SGLang's generates a token and takes about a
    # second, longer than a probe waits. The model list is part of the API.
    if not entry.launchable or entry.runtime == "sglang":
        return f"{entry.url}/models"
    return f"http://127.0.0.1:{entry.port}/health"


def _model(name: str, entry: ModelEntry) -> Model:
    memory = entry.memory
    return Model(
        name=name,
        role=entry.role,
        model=entry.served_model,
        url=entry.url,
        probe_url=_probe_url(entry),
        runtime=entry.runtime,
        default_params=entry.default_params,
        input_format=entry.input_format,
        memory={"gpu_gib": memory.gpu_gib, "host_gib": memory.host_gib} if memory else None,
        auto_start=entry.auto_start,
        fallbacks=tuple(entry.fallbacks),
    )


class ContainerNames:
    """Names of the entries that have a container, so that a loading model shows as starting."""

    def __init__(
        self,
        list_names: Callable[[], set[str]] | None = None,
        *,
        ttl_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._list = list_names or self._from_docker
        self._ttl_s = ttl_s
        self._clock = clock
        self._seen: tuple[float, set[str]] | None = None

    @staticmethod
    def _from_docker() -> set[str]:
        try:
            containers = Launcher().containers()
        except (LauncherError, OSError):
            return set()  # no docker here: a model is running or stopped
        return {c.model_name for c in containers if c.state not in ("exited", "dead")}

    def __call__(self) -> set[str]:
        now = self._clock()
        if self._seen is None or now - self._seen[0] >= self._ttl_s:
            self._seen = (now, self._list())
        return self._seen[1]


class Registry:
    def __init__(
        self,
        models: Sequence[Model],
        aliases: dict[str, tuple[str, dict[str, Any]]],
        prober: Prober,
        containers: Callable[[], set[str]] = set,
    ) -> None:
        self.models = {m.name: m for m in models}
        self.aliases = aliases
        self._prober = prober
        self._containers = containers

    @classmethod
    def from_catalogue(
        cls,
        catalogue: Catalogue,
        prober: Prober | None = None,
        containers: Callable[[], set[str]] | None = None,
    ) -> Registry:
        return cls(
            [_model(name, entry) for name, entry in catalogue.models.items()],
            {name: (a.model, a.default_params) for name, a in catalogue.aliases.items()},
            prober or Prober(),
            containers or ContainerNames(),
        )

    def _named(self, requested: str) -> list[Model]:
        """Alias, then entry name, then model id (which several entries may serve)."""
        if requested in self.aliases:
            return [self.models[self.aliases[requested][0]]]
        if requested in self.models:
            return [self.models[requested]]
        return [m for m in self.models.values() if m.model == requested]

    def alive(self, models: Sequence[Model]) -> list[Model]:
        """Those of ``models`` whose server answers, in the same order."""
        answers = self._prober.alive([m.probe_url for m in models])
        return [m for m, up in zip(models, answers, strict=True) if up]

    def note(self, name: str, up: bool) -> None:
        """A model was just started or stopped: no need to wait for the next probe."""
        self._prober.note(self.models[name].probe_url, up)

    def fitting(self, requested: str, roles: Sequence[str]) -> list[Model]:
        """The entries a request's ``model`` can mean on an endpoint that serves ``roles``."""
        named = self._named(requested)
        if not named:
            raise UnknownModel(f"There is no model '{requested}'.", param="model")
        fitting = [m for m in named if m.role in roles]
        if not fitting:
            raise BadRequest(
                f"'{requested}' has the role {named[0].role}; this endpoint takes "
                f"{' or '.join(roles)} models.",
                param="model",
            )
        return fitting

    def resolved(self, requested: str, model: Model) -> Resolved:
        """``model`` with the defaults of the entry and of the alias that was asked for."""
        alias_params = self.aliases[requested][1] if requested in self.aliases else {}
        return Resolved(model, {**model.default_params, **alias_params})

    @staticmethod
    def not_running(requested: str, model: Model, note: str = "") -> ModelNotRunning:
        """The message ends with the command, so that it can be copied."""
        how = ""
        if model.runtime:
            how = "Send the header X-Auto-Start: true, or start" if model.auto_start else "Start"
            how = f" {how} it with: uv run python -m app.aux_models up {model.name}"
        return ModelNotRunning(f"The model '{requested}' is not running.{note}{how}")

    def resolve(self, requested: str, roles: Sequence[str]) -> Resolved:
        """The running server for a request's ``model`` on an endpoint that serves ``roles``."""
        fitting = self.fitting(requested, roles)
        running = self.alive(fitting)
        if not running:
            raise self.not_running(requested, fitting[0])
        return self.resolved(requested, running[0])

    def running(self, role: str) -> list[Model]:
        """The models of one role that answer now, in the catalogue's order."""
        return self.alive([m for m in self.models.values() if m.role == role])

    def listing(self) -> list[Listed]:
        """Every alias and entry, stopped ones included."""
        models = list(self.models.values())
        up = {m.name for m in self.alive(models)}
        started = self._containers()

        def status(model: Model) -> Status:
            if model.name in up:
                return "running"
            return "starting" if model.name in started else "stopped"

        names = [(alias, self.models[target]) for alias, (target, _) in self.aliases.items()]
        names += [(m.name, m) for m in models]
        return [Listed(name, model, status(model)) for name, model in names]

    def find(self, requested: str) -> Listed | None:
        """One listed name; a model id stands for the first entry serving it."""
        listed = {item.name: item for item in self.listing()}
        if requested in listed:
            return listed[requested]
        named = self._named(requested)
        if not named:
            return None
        best = min(named, key=lambda m: listed[m.name].status != "running")
        return Listed(requested, best, listed[best.name].status)
