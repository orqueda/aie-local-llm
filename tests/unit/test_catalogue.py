"""The shipped ``config/models.yaml``."""

from collections.abc import Iterator
from typing import Any

import pytest

from app.core.catalogue import ROLES, Catalogue, get_catalogue, reset_catalogue


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    reset_catalogue()
    yield
    reset_catalogue()


def test_every_role_has_a_model_and_each_port_is_one_entry() -> None:
    catalogue = get_catalogue()
    assert {entry.role for entry in catalogue.models.values()} == set(ROLES)
    ports = [entry.port for entry in catalogue.models.values()]
    assert len(ports) == len(set(ports))
    # Kept free for other services, and the gateway's own port.
    assert not {8123, 9000, 54322} & set(ports)
    assert catalogue.gateway.port not in ports


def test_the_gateway_listens_on_loopback() -> None:
    gateway = get_catalogue().gateway
    assert (gateway.host, gateway.port) == ("127.0.0.1", 9100)


def test_the_decision_model_answers_to_its_client_librarys_names() -> None:
    aliases = get_catalogue().aliases
    assert {aliases[n].model for n in ("kev-latest", "jev-latest", "decision-fast")} == {"kev-4b"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"aliases": {"qwen3.5-9b": {"model": "gemma-4-26b"}}}, "hides a model"),
        ({"aliases": {"Qwen/Qwen3.5-9B": {"model": "gemma-4-26b"}}}, "not a usable alias"),
        ({"aliases": {"fast": {"model": "nope"}}}, "unknown model"),
        ({"gateway": {"port": 8000}}, "gateway's port"),
    ],
)
def test_bad_gateway_settings_are_rejected(change: dict[str, Any], message: str) -> None:
    data = get_catalogue().model_dump() | change
    with pytest.raises(ValueError, match=message):
        Catalogue.model_validate(data)


def test_catalogue_is_cached() -> None:
    assert get_catalogue() is get_catalogue()


def test_names_that_are_not_listed_are_reported() -> None:
    with pytest.raises(ValueError, match="no model 'nope'; known: qwen3.5-9b"):
        get_catalogue().get("nope")


def _entry(role: str, **extra: Any) -> dict[str, Any]:
    kind = {"chat": "chat", "embed": "embeddings", "rerank": "classify"}[role]
    return {"description": "d", "role": role, "kind": kind, "model": "org/m", **extra}


def _remote(role: str, **extra: Any) -> dict[str, Any]:
    return _entry(role, base_url="http://s.test/v1", **extra)


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ({"a": _remote("chat", auto_start=True)}, "this repository starts"),
        ({"a": _remote("chat", fallbacks=["a"])}, "another model"),
        ({"a": _remote("chat", fallbacks=["nope"])}, "unknown fallback"),
        ({"a": _remote("chat", fallbacks=["b"]), "b": _remote("embed")}, "another role"),
        ({"a": _remote("rerank", fallbacks=["b"]), "b": _remote("rerank")}, "only chat and"),
        ({"a": _remote("embed", fallbacks=["b"]), "b": _remote("embed")}, "same vector_space"),
        (
            {
                "a": _remote("embed", fallbacks=["b"], vector_space="x"),
                "b": _remote("embed", vector_space="y"),
            },
            "same vector_space",
        ),
    ],
)
def test_bad_fallbacks_are_rejected(models: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Catalogue.model_validate({"memory": {"reserve_gib": 8}, "models": models})


def test_every_model_can_start_on_request_but_only_when_asked() -> None:
    catalogue = get_catalogue()
    assert not catalogue.gateway.auto_start
    assert all(entry.auto_start for entry in catalogue.models.values() if entry.runtime)
    assert not any(entry.fallbacks for entry in catalogue.models.values())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"socket_dir": "~/.cache/aie-local-llm/sockets"}, "outside cache_dir"),
        ({"compose_dir": "~/.cache/aie-local-llm/compose"}, "compose_dir must be outside"),
        ({"models": {"qwen3.8-27b-gguf": {"unix_socket": True}}}, "for vLLM and SGLang"),
        ({"models": {"kev-4b": {"bridge_image": None}}}, "bridge_image pinned"),
        ({"models": {"kev-4b": {"bridge_image": "alpine/socat:latest"}}}, "bridge_image pinned"),
    ],
)
def test_bad_socket_settings_are_rejected(change: dict[str, Any], message: str) -> None:
    data = get_catalogue().model_dump()
    for name, extra in change.pop("models", {}).items():
        data["models"][name] |= extra
    with pytest.raises(ValueError, match=message):
        Catalogue.model_validate(data | change)


def test_the_vllm_and_sglang_models_are_the_ones_on_a_socket() -> None:
    models = get_catalogue().models
    on_a_socket = {name for name, entry in models.items() if entry.unix_socket}
    assert on_a_socket == {
        name for name, entry in models.items() if entry.runtime in ("vllm", "sglang")
    }
