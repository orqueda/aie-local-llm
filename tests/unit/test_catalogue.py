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
