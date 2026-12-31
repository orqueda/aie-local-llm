"""The names a request can use, the model server behind each, and whether it answers.

A model the launcher starts is registered by its container's labels: it is served while the
container exists, at the port the container publishes, whether or not the catalogue lists the model.
Stopping the container removes it. A server run elsewhere needs no registration.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from app.aux_models.launcher import Container, Launcher, LauncherError
from app.core import unix_sockets
from app.core.catalogue import Catalogue, ModelEntry
from app.services.errors import BadRequest, ModelNotRunning, UnknownModel
from app.services.health import Prober

Status = Literal["running", "starting", "stopped"]

logger = logging.getLogger("uvicorn.error")  # the log the server prints
_GONE = ("exited", "dead")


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
    registered: bool = False
    """A container of this repository serves it."""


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


def _probe_url(url: str, runtime: str | None) -> str:
    # A server run elsewhere may have no /health, and SGLang's generates a token and takes about a
    # second, longer than a probe waits. The model list is part of the API.
    if runtime is None or runtime == "sglang":
        return f"{url}/models"
    return f"{url.removesuffix('/v1')}/health"


def _model(name: str, entry: ModelEntry) -> Model:
    memory = entry.memory
    return Model(
        name=name,
        role=entry.role,
        model=entry.served_model,
        url=entry.url,
        probe_url=_probe_url(entry.url, entry.runtime),
        runtime=entry.runtime,
        default_params=entry.default_params,
        input_format=entry.input_format,
        memory={"gpu_gib": memory.gpu_gib, "host_gib": memory.host_gib} if memory else None,
        auto_start=entry.auto_start,
        fallbacks=tuple(entry.fallbacks),
    )


def _registered(container: Container, listed: Model | None) -> Model:
    """What the container serves, with the catalogue's settings for its name if it has any."""
    if container.socket:
        url = unix_sockets.url_for(container.model_name, container.socket)
    else:
        url = f"http://127.0.0.1:{container.port}/v1"
    runtime = container.runtime or (listed.runtime if listed else None)
    model = listed or Model(container.model_name, container.role, container.model, url, url)
    return replace(
        model,
        role=container.role,
        model=container.model,
        url=url,
        probe_url=_probe_url(url, runtime),
        runtime=runtime,
        registered=True,
    )


class Registrations:
    """The containers that serve models, read from docker and kept briefly."""

    def __init__(
        self,
        list_containers: Callable[[], Sequence[Container]] | None = None,
        *,
        ttl_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._list = list_containers or self._from_docker
        self._ttl_s = ttl_s
        self._clock = clock
        self._read_at: float | None = None
        self._found: list[Container] = []
        self._failing = False
        self._lock = threading.Lock()

    @staticmethod
    def _from_docker() -> list[Container]:
        return Launcher().containers()

    def _stale(self) -> bool:
        return self._read_at is None or self._clock() - self._read_at >= self._ttl_s

    def __call__(self) -> list[Container]:
        if self._stale():
            with self._lock:  # requests that arrive during a read wait for it
                if self._stale():
                    self._read()
        return self._found

    def _read(self) -> None:
        now = self._clock()
        try:
            found = self._list()
        except (LauncherError, OSError) as exc:
            # What was registered stays: one failed read must not take every model away.
            if not self._failing:
                logger.warning("The model containers could not be listed: %s", exc)
            self._failing = True
        else:
            self._found = [c for c in found if c.state not in _GONE]
            self._failing = False
        self._read_at = now

    def forget(self) -> None:
        """Read again at the next call: a model was just started or stopped."""
        self._read_at = None


class Registry:
    def __init__(
        self,
        models: Sequence[Model],
        aliases: dict[str, tuple[str, dict[str, Any]]],
        prober: Prober,
        registrations: Registrations | None = None,
    ) -> None:
        self._listed = {m.name: m for m in models}
        self.aliases = aliases
        self._prober = prober
        self._registrations = registrations or Registrations()

    @classmethod
    def from_catalogue(
        cls,
        catalogue: Catalogue,
        prober: Prober | None = None,
        registrations: Registrations | None = None,
    ) -> Registry:
        return cls(
            [_model(name, entry) for name, entry in catalogue.models.items()],
            {name: (a.model, a.default_params) for name, a in catalogue.aliases.items()},
            prober or Prober(),
            registrations,
        )

    @property
    def models(self) -> dict[str, Model]:
        """The catalogue's entries and the registered models it does not list, by name."""
        found = dict(self._listed)
        for container in self._registrations():
            name = container.model_name
            found[name] = _registered(container, self._listed.get(name))
        return found

    def _named(self, requested: str) -> list[Model]:
        """Alias, then entry name, then model id (which several entries may serve)."""
        models = self.models
        if requested in self.aliases:
            return [models[self.aliases[requested][0]]]
        if requested in models:
            return [models[requested]]
        return [m for m in models.values() if m.model == requested]

    def alive(self, models: Sequence[Model]) -> list[Model]:
        """Those of ``models`` whose server answers, in the same order.

        A local model must be registered: something else on its port is not taken for it.
        """
        known = [m for m in models if m.registered or m.runtime is None]
        answers = self._prober.alive([m.probe_url for m in known])
        return [m for m, up in zip(known, answers, strict=True) if up]

    def note(self, name: str, up: bool) -> None:
        """A model was just started or stopped: no need to wait for the next read or probe."""
        if name in self._listed:
            self._prober.note(self._listed[name].probe_url, up)
        self._registrations.forget()

    def named(self, requested: str) -> list[Model]:
        """The entries a request's ``model`` can mean."""
        named = self._named(requested)
        if not named:
            raise UnknownModel(f"There is no model '{requested}'.", param="model")
        return named

    def startable(self, requested: str) -> list[str]:
        """The entries ``requested`` can mean that the launcher starts, and so can stop."""
        local = [m.name for m in self.named(requested) if m.runtime]
        if not local:
            raise BadRequest(
                f"'{requested}' runs elsewhere and is not stopped from here.", param="model"
            )
        return local

    def fitting(self, requested: str, roles: Sequence[str]) -> list[Model]:
        """The entries a request's ``model`` can mean on an endpoint that serves ``roles``."""
        named = self.named(requested)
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
        """Every alias, entry and registered model, stopped ones included."""
        models = self.models
        up = {m.name for m in self.alive(list(models.values()))}

        def status(model: Model) -> Status:
            if model.name in up:
                return "running"
            return "starting" if model.registered else "stopped"

        names = [(alias, models[target]) for alias, (target, _) in self.aliases.items()]
        names += list(models.items())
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
