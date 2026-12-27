"""The chat model checks, run against a fake server: no GPU, container or network."""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from bench import aux_identity as identity
from bench import chat_check as cc

DATA = json.loads(cc.DATA_PATH.read_text(encoding="utf-8"))
TOKENS = {"low": 50, "medium": 100, "high": 200}


def reply(content: str, *, reasoning: str = "Thinking.", tokens: int = 20, **usage: int) -> Any:
    return {
        "choices": [
            {
                "message": {"content": content, "reasoning": reasoning},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": tokens, **usage},
    }


def good_server(body: dict[str, Any]) -> Any:
    prompt = body["messages"][0]["content"]
    if "response_format" in body:
        item = next(i for i in DATA["statements"] if i["statement"] in prompt)
        return reply(json.dumps({"verdict": item["verdict"], "reason": "It says so."}))
    for question in DATA["reasoning"] + DATA["known"]:
        if question["question"] == prompt:
            tokens = TOKENS.get(body.get("reasoning_effort", "low"), 20)
            return reply(f"The answer is {question['answer']}.", tokens=tokens)
    return reply("A report.", tokens=body["max_tokens"], prompt_tokens=len(prompt) // 4)


def client_for(server: Callable[[dict[str, Any]], Any]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(404)
        return httpx.Response(200, json=server(json.loads(request.content)))

    return httpx.Client(transport=httpx.MockTransport(handler))


def config(**kwargs: Any) -> cc.Config:
    return cc.Config("http://server/v1", "m", "label", "container", **kwargs)


def checks(server: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
    return cc.run_checks(client_for(server), config())


def test_a_well_behaved_server_passes_every_check() -> None:
    result = checks(good_server)
    assert all(check["passed"] for check in result.values()), result
    levels = result["json_schema"]["levels"]
    assert [level["in_flight"] for level in levels] == [1, 8, 24]
    assert [level["requests"] for level in levels] == [12, 12, 24]
    assert levels[0]["expected_verdict"] == 12
    assert result["repeatability"]["same_verdict"] == 12


@pytest.mark.parametrize(
    "content",
    [
        'Sure! {"verdict": "supported", "reason": "x"}',
        '{"verdict": "maybe", "reason": "x"}',
        '{"verdict": "supported"}',
        '{"verdict": "supported", "reason": "x", "extra": 1}',
    ],
)
def test_content_outside_the_schema_fails(content: str) -> None:
    def server(body: dict[str, Any]) -> Any:
        return reply(content) if "response_format" in body else good_server(body)

    result = checks(server)
    assert not result["json_schema"]["passed"] and not result["repeatability"]["passed"]
    assert result["json_schema"]["levels"][0]["failures"]


def test_missing_separate_reasoning_fails_the_schema_check() -> None:
    def server(body: dict[str, Any]) -> Any:
        out = good_server(body)
        out["choices"][0]["message"]["reasoning"] = None
        return out

    assert not checks(server)["json_schema"]["passed"]


def test_effort_that_does_not_change_the_length_fails() -> None:
    def server(body: dict[str, Any]) -> Any:
        return good_server({k: v for k, v in body.items() if k != "reasoning_effort"})

    assert not checks(server)["reasoning_effort"]["passed"]


def test_a_verdict_that_changes_between_runs_fails() -> None:
    calls = 0

    def server(body: dict[str, Any]) -> Any:
        nonlocal calls
        if "response_format" not in body:
            return good_server(body)
        calls += 1
        verdict = "supported" if calls % 2 else "contradicted"
        return reply(json.dumps({"verdict": verdict, "reason": "x"}))

    assert not checks(server)["repeatability"]["passed"]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("<|channel|>final", "channel marker"),
        ("ok \ufffd", "control or replacement character"),
        ("the same " * 20, "repetition loop"),
        ("!!!!" * 40, "repetition loop"),
    ],
)
def test_garbled_output_is_found(text: str, why: str) -> None:
    assert cc.garbled(text) == why

    def server(body: dict[str, Any]) -> Any:
        out = good_server(body)
        out["choices"][0]["message"]["reasoning"] = text
        return out

    assert not checks(server)["garbled_output"]["passed"]


def test_ordinary_text_is_not_garbled() -> None:
    assert cc.garbled("The pumps passed. The valves passed.\n\n| a | b |\n|---|---|") is None


def test_wrong_known_answer_fails() -> None:
    def server(body: dict[str, Any]) -> Any:
        if body["messages"][0]["content"] == DATA["known"][0]["question"]:
            return reply("101")
        return good_server(body)

    result = checks(server)["garbled_output"]
    assert not result["passed"] and result["known_correct"] == 7


def test_http_errors_are_recorded_not_raised() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    result = cc.run_checks(client, config())
    assert not any(check["passed"] for check in result.values())
    with pytest.raises(RuntimeError, match="500"):
        cc.measure_perf(client, config())


def switch_server(body: dict[str, Any]) -> Any:
    """A model that reasons only when the request turns thinking on."""
    out = good_server(body)
    on = body.get("chat_template_kwargs", {}).get("enable_thinking", False)
    out["choices"][0]["message"]["reasoning"] = "Thinking." if on else None
    out["usage"]["completion_tokens"] = 200 if on else 5
    return out


def test_a_model_with_a_thinking_switch_is_checked_both_ways() -> None:
    result = cc.run_checks(client_for(switch_server), config(thinking_switch=True))
    assert list(result) == [
        "json_schema",
        "json_schema_thinking",
        "thinking_switch",
        "repeatability",
        "repeatability_thinking",
        "garbled_output",
    ]
    assert all(check["passed"] for check in result.values()), result
    assert result["thinking_switch"]["modes"]["on"]["mean_completion_tokens"] == 200


@pytest.mark.parametrize("reasoning", ["Always thinking.", None])
def test_a_switch_that_does_nothing_fails(reasoning: str | None) -> None:
    def server(body: dict[str, Any]) -> Any:
        out = good_server(body)
        out["choices"][0]["message"]["reasoning"] = reasoning
        return out

    result = cc.run_checks(client_for(server), config(thinking_switch=True))
    assert not result["thinking_switch"]["passed"]
    failed = "json_schema" if reasoning else "json_schema_thinking"
    assert not result[failed]["passed"]


def test_perf_grid_has_unique_prompts_and_counts_full_length_outputs() -> None:
    prompts: list[str] = []

    def server(body: dict[str, Any]) -> Any:
        prompts.append(body["messages"][0]["content"])
        out = good_server(body)
        out["choices"][0]["finish_reason"] = "length"
        return out

    cfg = config(prompt_tokens=[1000], concurrencies=[1, 8], repeats=2, max_tokens=64)
    grid = cc.measure_perf(client_for(server), cfg)
    assert [(c["in_flight"], c["requests"]) for c in grid] == [(1, 4), (8, 16)]
    assert all(c["truncated"] == 0 and c["latency_p95_s"] is not None for c in grid)
    assert len(prompts) == len(set(prompts)) == 1 + 2 * (4 + 16)

    first_run = set(prompts[1:])
    prompts.clear()
    cc.measure_perf(client_for(server), replace(cfg, first_seed=1000))
    assert first_run.isdisjoint(prompts[1:])


def test_main_writes_the_result_and_exits_by_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(identity, "server_identity", lambda *a: {"container": "c"})
    monkeypatch.setattr(identity, "gpu_memory_mib", lambda name: 1)
    client = client_for(good_server)
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    argv = ["checks", "--model", "m", "--label", "l", "--container", "c", "--out", str(tmp_path)]
    assert cc.main(argv) == 0
    saved = json.loads((tmp_path / "l.json").read_text())
    assert saved["checks"]["json_schema"]["passed"] and saved["gpu_memory_mib"] == 1
