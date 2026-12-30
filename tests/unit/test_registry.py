"""Names, default parameters and status, on the shipped catalogue."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from app.aux_models.launcher import Container, LauncherError
from app.core.catalogue import get_catalogue
from app.services.errors import BadRequest, ModelNotRunning, UnknownModel
from app.services.health import Prober, answers
from app.services.registry import Registrations, Registry
from tests.fake_launcher import container


def registry(up: set[str]) -> Registry:
    """The shipped catalogue, with the named models answering."""
    catalogue = get_catalogue()
    ports = {catalogue.models[name].port for name in up}
    urls = {
        f"http://127.0.0.1:{port}{path}" for port in ports for path in ("/health", "/v1/models")
    }
    containers = [container(catalogue, name) for name in up]
    return Registry.from_catalogue(
        catalogue, Prober(urls.__contains__, ttl_s=0), Registrations(lambda: containers, ttl_s=0)
    )


def test_sglang_servers_are_probed_on_their_model_list() -> None:
    models = registry(set()).models
    assert models["qwen3.5-9b"].probe_url == "http://127.0.0.1:8000/health"
    assert models["kev-4b"].probe_url == "http://127.0.0.1:8003/v1/models"
    assert models["qwen2.5-3b-sglang"].probe_url == "http://127.0.0.1:30000/v1/models"


def test_resolve_by_alias_name_or_model_id() -> None:
    reg = registry({"gemma-4-26b"})
    for name in ("judge", "gemma-4-26b", "nvidia/Gemma-4-26B-A4B-NVFP4"):
        assert reg.resolve(name, ["chat"]).model.name == "gemma-4-26b"
    assert reg.resolve("judge", ["chat"]).default_params == {"temperature": 0.0, "max_tokens": 512}
    assert reg.resolve("gemma-4-26b", ["chat"]).default_params == {}


def test_a_model_id_goes_to_the_first_entry_that_runs() -> None:
    model = "nvidia/Qwen3.8-27B-NVFP4"
    one = registry({"qwen3.8-27b-long"}).resolve(model, ["chat"])
    assert one.model.name == "qwen3.8-27b-long"
    both = registry({"qwen3.8-27b", "qwen3.8-27b-long"})
    assert both.resolve(model, ["chat"]).model.name == "qwen3.8-27b"


def test_a_configured_model_that_is_not_running_says_how_to_start_it() -> None:
    with pytest.raises(ModelNotRunning, match="up gpt-oss-120b"):
        registry(set()).resolve("gpt-oss-120b", ["chat"])


def test_unknown_names_and_wrong_roles() -> None:
    reg = registry({"embed-8b"})
    with pytest.raises(UnknownModel):
        reg.resolve("unknown", ["chat"])
    with pytest.raises(BadRequest, match="role embed"):
        reg.resolve("embed-default", ["chat"])


def test_running_is_listed_by_role() -> None:
    reg = registry({"embed-8b", "parse", "qwen3.5-9b", "kev-4b"})
    assert [m.name for m in reg.running("chat")] == ["qwen3.5-9b"]
    assert [m.name for m in reg.running("decision")] == ["kev-4b"]
    assert reg.running("rerank") == []


def unlisted(name: str, port: str, role: str = "chat", runtime: str = "vllm") -> Container:
    return Container(
        f"aie-local-llm-{name}",
        name,
        f"org/{name}",
        role,
        port,
        "4",
        "1",
        "running",
        "",
        "",
        runtime,
    )


def test_a_container_registers_its_model_and_port() -> None:
    catalogue = get_catalogue()
    up = [container(catalogue, "qwen3.5-9b", port=8500), unlisted("other", "8000")]
    probed: list[str] = []

    def get(url: str) -> bool:
        probed.append(url)
        return True

    reg = Registry.from_catalogue(catalogue, Prober(get, ttl_s=0), Registrations(lambda: up))
    # On the port it was started with, under its alias and the catalogue's settings.
    found = reg.resolve("chat-main", ["chat"]).model
    assert found.url == "http://127.0.0.1:8500/v1"
    assert probed == ["http://127.0.0.1:8500/health"]
    # A model the catalogue does not list, by name or id; port 8000 is not taken for the default.
    assert reg.resolve("org/other", ["chat"]).model.url == "http://127.0.0.1:8000/v1"
    assert [m.name for m in reg.running("chat")] == ["qwen3.5-9b", "other"]
    assert {item.name: item.status for item in reg.listing()}["other"] == "running"


def test_an_unregistered_local_model_is_not_running_even_if_its_port_answers() -> None:
    reg = Registry.from_catalogue(
        get_catalogue(), Prober(lambda url: True, ttl_s=0), Registrations(list)
    )
    with pytest.raises(ModelNotRunning):
        reg.resolve("chat-main", ["chat"])
    assert {item.status for item in reg.listing()} == {"stopped"}


def test_stopping_the_container_removes_the_model() -> None:
    up = [unlisted("other", "8500", runtime="sglang")]
    registrations = Registrations(lambda: up, ttl_s=60)
    reg = Registry.from_catalogue(get_catalogue(), Prober(lambda url: True), registrations)
    assert reg.resolve("other", ["chat"]).model.probe_url == "http://127.0.0.1:8500/v1/models"
    up.clear()
    reg.note("other", False)
    with pytest.raises(UnknownModel):
        reg.resolve("other", ["chat"])


def test_registrations_are_kept_briefly_and_survive_a_failed_read() -> None:
    now = [0.0]
    reads: list[int] = []
    gone = unlisted("gone", "8501")
    gone.state = "exited"

    def read() -> list[Container]:
        reads.append(1)
        if len(reads) == 2:
            raise LauncherError("docker ps failed")
        return [unlisted("a", "8500"), gone]

    registrations = Registrations(read, ttl_s=3, clock=lambda: now[0])
    assert [c.model_name for c in registrations()] == ["a"]
    assert [c.model_name for c in registrations()] == ["a"]
    now[0] = 3
    assert [c.model_name for c in registrations()] == ["a"]
    registrations.forget()
    registrations()
    assert len(reads) == 3


def test_probe_results_are_kept_briefly() -> None:
    now = [0.0]
    probed: list[str] = []

    def get(url: str) -> bool:
        probed.append(url)
        return True

    prober = Prober(get, ttl_s=3, clock=lambda: now[0])
    assert prober.alive(["a", "b", "a"]) == [True, True, True]
    now[0] = 2
    prober.alive(["a"])
    assert sorted(probed) == ["a", "b"]
    now[0] = 3
    prober.alive(["a"])
    assert probed.count("a") == 2


def test_requests_that_arrive_together_share_one_probe() -> None:
    probed: list[str] = []
    together = threading.Barrier(16)

    def slow(url: str) -> bool:
        probed.append(url)
        time.sleep(0.05)
        return True

    prober = Prober(slow)

    def ask(_: int) -> list[bool]:
        together.wait()
        return prober.alive(["a"])

    with ThreadPoolExecutor(max_workers=16) as pool:
        assert list(pool.map(ask, range(16))) == [[True]] * 16
    assert probed == ["a"]


def test_probes_reuse_one_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def get(url: str) -> httpx.Response:
        if url == "gone":
            raise httpx.ConnectError("refused")
        return httpx.Response(200 if url == "up" else 503)

    monkeypatch.setattr("app.services.health._CLIENT.get", get)
    assert [answers(u) for u in ("up", "loading", "gone")] == [True, False, False]
