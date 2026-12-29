"""Names, default parameters and status, on the shipped catalogue."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from app.core.catalogue import get_catalogue
from app.services.errors import BadRequest, ModelNotRunning, UnknownModel
from app.services.health import Prober, answers
from app.services.registry import ContainerNames, Registry


def registry(up: set[str]) -> Registry:
    """The shipped catalogue, with the named models answering."""
    catalogue = get_catalogue()
    ports = {catalogue.models[name].port for name in up}
    urls = {
        f"http://127.0.0.1:{port}{path}" for port in ports for path in ("/health", "/v1/models")
    }
    return Registry.from_catalogue(catalogue, Prober(urls.__contains__, ttl_s=0), set)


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


def test_container_names_are_read_briefly_cached() -> None:
    now = [0.0]
    calls: list[int] = []

    def names() -> set[str]:
        calls.append(1)
        return {"a"}

    cached = ContainerNames(names, ttl_s=3, clock=lambda: now[0])
    assert cached() == {"a"} == cached()
    now[0] = 3
    cached()
    assert len(calls) == 2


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
