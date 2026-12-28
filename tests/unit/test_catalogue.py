"""The shipped ``config/models.yaml``."""

from collections.abc import Iterator

import pytest

from app.core.catalogue import ROLES, get_catalogue, reset_catalogue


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
    assert not {8123, 9000, 9100, 54322} & set(ports)


def test_catalogue_is_cached() -> None:
    assert get_catalogue() is get_catalogue()


def test_names_that_are_not_listed_are_reported() -> None:
    with pytest.raises(ValueError, match="no model 'nope'; known: qwen3.5-9b"):
        get_catalogue().get("nope")
