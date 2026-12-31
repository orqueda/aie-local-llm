"""Reading the keys, and the ``app.keys`` tool that writes them."""

import stat
from pathlib import Path

import pytest
from dotenv import dotenv_values

from app import keys
from app.services.auth import KeyConfigError, digest, find, host_name, parse_keys

HASHES = "AIE_INFERENCE_KEY_HASHES"


def test_keys_are_read_with_their_scopes() -> None:
    value = f"a:{digest('one')}, b:{digest('two').upper()}:admin,"
    read = parse_keys(value, "plain")
    assert [(k.label, k.scope) for k in read] == [
        ("a", "infer"),
        ("b", "admin"),
        ("gateway-api-key", "admin"),
    ]
    found = find(read, "two")
    assert found is not None and found.label == "b"
    assert find(read, "three") is None
    assert parse_keys("") == ()


@pytest.mark.parametrize(
    "value",
    [
        "aie_sk_a_raw_key_pasted_here",
        "a:aie_sk_a_raw_key_pasted_here",
        f"a:{digest('one')}:owner",
        f"a:{digest('one')}:",
        f"bad label:{digest('one')}",
    ],
)
def test_a_bad_entry_is_refused_without_repeating_it(value: str) -> None:
    with pytest.raises(KeyConfigError) as error:
        parse_keys(value)
    assert "entry 1" in str(error.value)
    assert "aie_sk" not in str(error.value)


@pytest.mark.parametrize(
    "value",
    [f"a:{digest('one')},a:{digest('two')}", f"a:{digest('one')},b:{digest('one')}"],
)
def test_labels_and_keys_are_used_once(value: str) -> None:
    with pytest.raises(KeyConfigError, match="same"):
        parse_keys(value)


def test_host_names() -> None:
    assert host_name("Example.test.:80") == "example.test"
    assert host_name("[fd00::1]:9100") == "fd00::1"
    for bad in ("", "a:b:c", "name:port", "user@host", "[::1"):
        assert host_name(bad) is None, bad


def test_a_new_key_is_written_and_not_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = tmp_path / ".env"
    env.write_text("# secrets\nHF_TOKEN=hf_placeholder\n")

    keys.main(["new", "ingest", "--env-file", str(env)])

    values = dotenv_values(env)
    key, hashes = values["AIE_KEY_INGEST"], values[HASHES]
    assert key and key.startswith("aie_sk_") and len(key) > 40
    assert hashes == f"ingest:{digest(key)}:infer"
    assert env.read_text().startswith("# secrets\nHF_TOKEN=hf_placeholder\n")
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [env]  # no temporary file left
    printed = "".join(capsys.readouterr())
    assert key not in printed and digest(key) not in printed


def test_a_second_key_joins_the_first(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(f"{HASHES}=\n")
    keys.create("ingest", "infer", env)
    assert keys.create("ops-team", "admin", env) == "AIE_KEY_OPS_TEAM"

    values = dotenv_values(env)
    read = parse_keys(values[HASHES] or "")
    assert [(k.label, k.scope) for k in read] == [("ingest", "infer"), ("ops-team", "admin")]
    assert find(read, values["AIE_KEY_OPS_TEAM"] or "") == read[1]
    assert env.read_text().count(f"{HASHES}=") == 1


def test_a_missing_env_file_is_created(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    keys.create("first", "metrics", env)
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert dotenv_values(env)["AIE_KEY_FIRST"]


@pytest.mark.parametrize("name", ["ingest", "Ingest", "bad name", ""])
def test_a_name_is_used_once_and_must_be_plain(tmp_path: Path, name: str) -> None:
    env = tmp_path / ".env"
    keys.create("ingest", "infer", env)
    before = env.read_text()
    with pytest.raises(SystemExit):
        keys.main(["new", name, "--env-file", str(env)])
    assert env.read_text() == before


def test_an_unreadable_list_is_left_alone(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(f"{HASHES}=broken\n")
    with pytest.raises(KeyConfigError):
        keys.create("ingest", "infer", env)
    assert env.read_text() == f"{HASHES}=broken\n"
