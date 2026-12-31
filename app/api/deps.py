from functools import lru_cache

from fastapi import Request

from app.core.catalogue import Gateway, get_catalogue
from app.services.auth import Caller
from app.services.errors import Forbidden
from app.services.lifecycle import Lifecycle
from app.services.parse_guards import ParseGuard
from app.services.registry import Registry
from app.services.reverse_proxy import Proxy


@lru_cache
def get_registry() -> Registry:
    return Registry.from_catalogue(get_catalogue())


def get_proxy(request: Request) -> Proxy:
    """The one proxy of the running application, made at startup."""
    proxy: Proxy = request.app.state.proxy
    return proxy


def get_lifecycle(request: Request) -> Lifecycle:
    lifecycle: Lifecycle = request.app.state.lifecycle
    return lifecycle


def get_parse_guard(request: Request) -> ParseGuard:
    """The one guard of the running application: its slots are shared by every request."""
    guard: ParseGuard = request.app.state.parse_guard
    return guard


def get_settings() -> Gateway:
    return get_catalogue().gateway


def require_admin(request: Request) -> None:
    """For routes that change what is running. The middleware says what the request's key allows."""
    caller: Caller | None = getattr(request.state, "caller", None)
    if caller is None or caller.scope != "admin":
        raise Forbidden("This needs a key with the admin scope.")
