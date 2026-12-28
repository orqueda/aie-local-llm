import pytest

from app.core.catalogue import Catalogue, get_catalogue
from app.services.engines.errors import EngineNotFoundError, EngineNotRunningError
from app.services.engines.health import Prober
from app.services.engines.registry import EngineRegistry


def registry(up: set[str]) -> EngineRegistry:
    """The shipped catalogue, with the named models answering."""
    catalogue = get_catalogue()
    urls = {f"http://127.0.0.1:{catalogue.models[name].port}/health" for name in up}
    return EngineRegistry.from_catalogue(catalogue, Prober(urls.__contains__, ttl_s=0))


def test_resolve_by_name_or_model_id() -> None:
    engines = registry({"gemma-4-26b"})
    by_name = engines.resolve("gemma-4-26b")
    assert by_name.model == "nvidia/Gemma-4-26B-A4B-NVFP4"
    assert engines.resolve("nvidia/Gemma-4-26B-A4B-NVFP4") is by_name


def test_a_model_id_goes_to_the_first_entry_that_runs() -> None:
    model = "nvidia/Qwen3.8-27B-NVFP4"
    assert registry({"qwen3.8-27b-long"}).resolve(model).name == "qwen3.8-27b-long"
    both = registry({"qwen3.8-27b", "qwen3.8-27b-long"})
    assert both.resolve(model).name == "qwen3.8-27b"
    assert both.resolve("qwen3.8-27b-long").name == "qwen3.8-27b-long"


def test_a_configured_model_that_is_not_running_says_how_to_start_it() -> None:
    with pytest.raises(EngineNotRunningError) as error:
        registry(set()).resolve("gpt-oss-120b")
    assert "up gpt-oss-120b" in error.value.safe_message


@pytest.mark.parametrize("name", ["unknown", "embed-8b"])
def test_only_chat_models_are_routed(name: str) -> None:
    with pytest.raises(EngineNotFoundError):
        registry({"embed-8b"}).resolve(name)


def test_running_is_listed_by_role() -> None:
    engines = registry({"embed-8b", "parse", "qwen3.5-9b"})
    assert [t.name for t in engines.running("chat")] == ["qwen3.5-9b"]
    assert [t.name for t in engines.running("parse")] == ["parse"]
    assert engines.running("rerank") == []


def test_a_server_run_elsewhere_is_probed_at_its_model_list() -> None:
    data = get_catalogue().model_dump()
    data["models"] = {
        "remote": {
            "description": "Elsewhere.",
            "role": "chat",
            "kind": "chat",
            "model": "org/model",
            "base_url": "http://192.0.2.1:8000/v1",
        }
    }
    probed: list[str] = []

    def answers(url: str) -> bool:
        probed.append(url)
        return True

    engines = EngineRegistry.from_catalogue(Catalogue.model_validate(data), Prober(answers))
    assert engines.resolve("remote").model == "org/model"
    assert probed == ["http://192.0.2.1:8000/v1/models"]


def test_probe_results_are_kept_briefly() -> None:
    now = [0.0]
    probed: list[str] = []

    def answers(url: str) -> bool:
        probed.append(url)
        return True

    prober = Prober(answers, ttl_s=3, clock=lambda: now[0])
    assert prober.alive(["a", "b", "a"]) == [True, True, True]
    now[0] = 2
    prober.alive(["a"])
    assert sorted(probed) == ["a", "b"]
    now[0] = 3
    prober.alive(["a"])
    assert probed.count("a") == 2
