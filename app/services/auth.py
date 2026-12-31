"""Who may call the gateway: API keys held as digests, and the hosts and origins a request may name.

Keys come from the environment (or ``.env``). ``AIE_INFERENCE_KEY_HASHES`` lists
``label:sha256[:scope]``, comma separated; ``GATEWAY_API_KEY`` is one plain key with every right.
With no key at all, only requests that reach a loopback address are answered.

The host and origin checks are for browsers: a web page must not reach the gateway under a name of
its own, or post to it from another site.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, get_args

from app.core.catalogue import Gateway

# "infer" uses the models, "admin" also stops them, "metrics" only reads /metrics.
Scope = Literal["infer", "admin", "metrics"]
SCOPES: tuple[Scope, ...] = get_args(Scope)

HASHES_VAR = "AIE_INFERENCE_KEY_HASHES"
PLAIN_VAR = "GATEWAY_API_KEY"
PLAIN_LABEL = "gateway-api-key"
# Answered without any check, so that a supervisor can check the process.
OPEN_PATHS = ("/health/liveliness", "/health/readiness")
LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
# A Host header: a name or a bracketed IPv6 address, and an optional port.
_HOST = re.compile(r"^(?:\[(?P<v6>[0-9a-fA-F:.]+)\]|(?P<name>[^\[\]:/@\s]+))(?::\d{1,5})?$")


class KeyConfigError(ValueError):
    """The key variables cannot be read. The message never repeats what they hold."""


@dataclass(frozen=True)
class Key:
    label: str
    digest: str
    scope: Scope


@dataclass(frozen=True)
class Caller:
    """A request that is let in."""

    scope: Scope
    label: str | None = None
    """The label of its key; ``None`` where no key was asked for."""


@dataclass(frozen=True)
class Refusal:
    status: int
    message: str
    type: str


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _scope(text: str) -> Scope | None:
    return next((scope for scope in SCOPES if scope == text), None)


@lru_cache(maxsize=8)
def parse_keys(hashes: str, plain: str = "") -> tuple[Key, ...]:
    """The keys behind the values of the two variables."""
    keys: list[Key] = []
    entries = [part.strip() for part in hashes.split(",") if part.strip()]
    for number, entry in enumerate(entries, start=1):
        label, _, rest = entry.partition(":")
        value, separator, name = rest.partition(":")
        scope = _scope(name) if separator else "infer"
        value = value.lower()
        if not LABEL.match(label) or not _DIGEST.match(value) or scope is None:
            raise KeyConfigError(
                f"{HASHES_VAR}: entry {number} is not label:sha256[:{'|'.join(SCOPES)}]"
            )
        keys.append(Key(label, value, scope))
    if plain:
        keys.append(Key(PLAIN_LABEL, digest(plain), "admin"))
    for field in ("label", "digest"):
        if len({getattr(key, field) for key in keys}) < len(keys):
            raise KeyConfigError(f"{HASHES_VAR}: two keys have the same {field}")
    return tuple(keys)


def configured_keys() -> tuple[Key, ...]:
    return parse_keys(os.environ.get(HASHES_VAR, ""), os.environ.get(PLAIN_VAR, ""))


def find(keys: Sequence[Key], token: str) -> Key | None:
    """The key ``token`` is. Every key is compared, so the time taken says nothing about which."""
    given = digest(token)
    found = None
    for key in keys:
        if hmac.compare_digest(key.digest, given):
            found = key
    return found


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _arrived_locally(server: str | None) -> bool:
    """Whether the connection reached a loopback address, whatever the server was told to bind.

    ``server`` is the local address of the connection; it is not an IP address on a Unix socket.
    """
    if server is None:
        return True
    try:
        return ipaddress.ip_address(server).is_loopback
    except ValueError:
        return True


def host_name(header: str) -> str | None:
    """The name in a Host header, without the port; ``None`` if it is not one."""
    match = _HOST.match(header)
    if not match:
        return None
    return (match["v6"] or match["name"]).lower().rstrip(".")


@dataclass(frozen=True)
class Access:
    """The access settings of ``config/models.yaml``."""

    require_auth: bool = False
    hosts: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
    origins: frozenset[str] = frozenset()

    @classmethod
    def from_settings(cls, settings: Gateway) -> Access:
        hosts = {host.lower() for host in settings.allowed_hosts}
        if settings.host not in ("0.0.0.0", "::"):
            hosts.add(settings.host.lower())  # the address it listens on is one of its names
        return cls(
            require_auth=settings.require_auth,
            hosts=frozenset(hosts),
            origins=frozenset(origin.lower() for origin in settings.allowed_origins),
        )

    def check_start(self, host: str) -> bool:
        """Whether there are keys; raise if a gateway on ``host`` must not start without."""
        if configured_keys():
            return True
        if self.require_auth or not is_loopback(host):
            why = "gateway.require_auth is set" if self.require_auth else f"{host} is not loopback"
            raise KeyConfigError(
                f"No API key is configured and {why}. Create one with: "
                "uv run python -m app.keys new NAME"
            )
        return False

    def admit(
        self,
        *,
        path: str,
        scheme: str,
        server: str | None,
        host: str,
        origin: str | None,
        authorization: str,
    ) -> Caller | Refusal:
        """Who is calling and what they may do, or why the request is refused."""
        if path in OPEN_PATHS:
            return Caller("infer")
        if host_name(host) not in self.hosts:
            return Refusal(
                400,
                "This gateway does not answer to that Host (gateway.allowed_hosts).",
                "invalid_request_error",
            )
        if origin is not None:
            own = f"{scheme}://{host}".lower()
            if origin.lower() not in {own, *self.origins}:
                return Refusal(
                    403,
                    "Requests from this origin are not accepted (gateway.allowed_origins).",
                    "permission_error",
                )
        keys = configured_keys()
        if not keys:
            if self.require_auth or not _arrived_locally(server):
                return Refusal(401, "A valid API key is required.", "authentication_error")
            return Caller("admin")
        kind, _, token = authorization.partition(" ")
        key = find(keys, token) if kind.lower() == "bearer" else None
        if key is None:
            return Refusal(401, "A valid API key is required.", "authentication_error")
        if key.scope == "metrics" and not (path == "/metrics" or path.startswith("/metrics/")):
            return Refusal(403, "This key only reads /metrics.", "permission_error")
        return Caller(key.scope, key.label)
