"""Check and time a reasoning chat model on its OpenAI-compatible endpoint, with synthetic data.

``checks``: JSON-schema output with requests in flight, reasoning effort, repeatability at
temperature 0 and garbled output. With ``--thinking-switch``, for a model that only turns reasoning
on and off, the JSON and repeatability checks run both ways and the effort check compares the two.
``perf``: tokens/s and p50/p95 latency by prompt length and requests in flight.

    uv run python bench/chat_check.py checks --model M --label L --container C
    uv run python bench/chat_check.py perf --model M --label L --container C --prompt-tokens 1000
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

# Run as a script, sys.path holds bench/ rather than the repository.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import aux_identity as identity  # noqa: E402
from bench.aux_bench import Sent, measure_cell, write_json  # noqa: E402
from bench.serve_bench import build_prefill_prompt, lines_for_tokens, memory_snapshot  # noqa: E402

DATA_PATH = Path(__file__).parent / "data/chat_checks.json"
EFFORTS = ("low", "medium", "high")
THINKING_OFF: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
THINKING_ON: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": True}}
# Channel markers of the model's chat format; none should reach a client.
_MARKERS = re.compile(r"<\|[a-z_]+\|>")
# A short piece of text repeated back to back many times: a generation loop.
_LOOP = re.compile(r"(\S.{3,40}?)\1{7,}", re.DOTALL)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["supported", "contradicted", "not_stated"]
    reason: str


@dataclass
class Config:
    base_url: str
    model: str
    label: str
    container: str
    concurrencies: list[int] = field(default_factory=lambda: [1, 8, 24])
    prompt_tokens: list[int] = field(default_factory=lambda: [1000, 8000])
    max_tokens: int = 512
    check_max_tokens: int = 4096
    repeats: int = 3
    first_seed: int = 0
    thinking_switch: bool = False
    timeout_s: float = 900.0


@dataclass
class Reply:
    content: str
    reasoning: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None


def garbled(text: str) -> str | None:
    """Why the text looks broken, or ``None``."""
    if _MARKERS.search(text):
        return "channel marker"
    if _CONTROL.search(text):
        return "control or replacement character"
    if _LOOP.search(text):
        return "repetition loop"
    return None


def chat(client: httpx.Client, cfg: Config, prompt: str, **extra: Any) -> Reply:
    body = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": cfg.check_max_tokens,
        **extra,
    }
    try:
        response = client.post(f"{cfg.base_url}/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        usage = data["usage"]
        return Reply(
            content=message.get("content") or "",
            reasoning=message.get("reasoning") or message.get("reasoning_content") or "",
            finish_reason=choice.get("finish_reason") or "",
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
        )
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        return Reply("", "", "", 0, 0, error=f"{type(exc).__name__}: {exc}"[:300])


def send_all(
    client: httpx.Client,
    cfg: Config,
    requests: Sequence[tuple[str, dict[str, Any]]],
    workers: int,
) -> list[Reply]:
    """The replies in the order of the requests, with ``workers`` of them in flight."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda r: chat(client, cfg, r[0], **r[1]), requests))


def statement_prompt(item: dict[str, str]) -> str:
    return (
        "Decide whether the passage supports the statement. Use 'supported' if the passage says "
        "so, 'contradicted' if it says otherwise, and 'not_stated' if it does not say. Answer as "
        f"JSON with the verdict and a one-sentence reason.\n\nPassage: {item['passage']}\n"
        f"Statement: {item['statement']}"
    )


def schema_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": "verdict", "schema": Verdict.model_json_schema(), "strict": True},
    }


def parse_verdict(reply: Reply) -> Verdict | None:
    """The verdict, if the whole message content is JSON that matches the schema."""
    if reply.error or reply.finish_reason != "stop":
        return None
    try:
        return Verdict.model_validate_json(reply.content)
    except ValidationError:
        return None


def check_schema(
    client: httpx.Client,
    cfg: Config,
    items: list[dict[str, str]],
    seen: list[Reply],
    extra: dict[str, Any] | None = None,
    *,
    reasoning: bool = True,
) -> dict[str, Any]:
    """Content matches the schema, with reasoning apart from it, or none when it is off."""
    levels = []
    for workers in cfg.concurrencies:
        chosen = [items[i % len(items)] for i in range(max(len(items), workers))]
        requests = [
            (statement_prompt(i), {"response_format": schema_format(), **(extra or {})})
            for i in chosen
        ]
        replies = send_all(client, cfg, requests, workers)
        seen += replies
        verdicts = [parse_verdict(r) for r in replies]
        failures = [
            {"error": r.error, "finish_reason": r.finish_reason, "content": r.content[:200]}
            for r, v in zip(replies, verdicts, strict=True)
            if v is None
        ]
        levels.append(
            {
                "in_flight": workers,
                "requests": len(replies),
                "valid": len(replies) - len(failures),
                "with_separate_reasoning": sum(bool(r.reasoning) for r in replies),
                "expected_verdict": sum(
                    v is not None and v.verdict == i["verdict"]
                    for i, v in zip(chosen, verdicts, strict=True)
                ),
                "failures": failures[:5],
            }
        )
    return {
        "passed": all(
            x["valid"] == x["requests"]
            and x["with_separate_reasoning"] == (x["requests"] if reasoning else 0)
            for x in levels
        ),
        "levels": levels,
    }


def check_effort(
    client: httpx.Client, cfg: Config, questions: list[dict[str, str]], seen: list[Reply]
) -> dict[str, Any]:
    efforts = {}
    means: list[int] = []
    errors = 0
    for effort in EFFORTS:
        requests = [(q["question"], {"reasoning_effort": effort}) for q in questions]
        replies = send_all(client, cfg, requests, 1)
        seen += replies
        means.append(round(statistics.mean(r.completion_tokens for r in replies)))
        errors += sum(bool(r.error) for r in replies)
        efforts[effort] = {
            "completion_tokens": [r.completion_tokens for r in replies],
            "mean_completion_tokens": means[-1],
            "correct": sum(
                q["answer"].lower() in r.content.lower()
                for q, r in zip(questions, replies, strict=True)
            ),
            "errors": [r.error for r in replies if r.error][:3],
        }
    ordered = means[0] < means[1] < means[2]
    return {"passed": ordered and not errors, "efforts": efforts}


def check_switch(
    client: httpx.Client, cfg: Config, questions: list[dict[str, str]], seen: list[Reply]
) -> dict[str, Any]:
    """Reasoning appears only when turned on, and makes the output longer."""
    modes: dict[str, dict[str, Any]] = {}
    for mode, extra in (("off", THINKING_OFF), ("on", THINKING_ON)):
        replies = send_all(client, cfg, [(q["question"], extra) for q in questions], 1)
        seen += replies
        modes[mode] = {
            "completion_tokens": [r.completion_tokens for r in replies],
            "mean_completion_tokens": round(statistics.mean(r.completion_tokens for r in replies)),
            "with_reasoning": sum(bool(r.reasoning) for r in replies),
            "correct": sum(
                q["answer"].lower() in r.content.lower()
                for q, r in zip(questions, replies, strict=True)
            ),
            "errors": [r.error for r in replies if r.error][:3],
        }
    off, on = modes["off"], modes["on"]
    return {
        "passed": off["with_reasoning"] == 0
        and on["with_reasoning"] == len(questions)
        and off["mean_completion_tokens"] < on["mean_completion_tokens"]
        and not off["errors"] + on["errors"],
        "modes": modes,
    }


def check_repeat(
    client: httpx.Client,
    cfg: Config,
    items: list[dict[str, str]],
    seen: list[Reply],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Each item several times, interleaved and in flight together, as a batch run would be."""
    requests = [
        (statement_prompt(i), {"response_format": schema_format(), **(extra or {})}) for i in items
    ] * cfg.repeats
    replies = send_all(client, cfg, requests, 8)
    seen += replies
    same_verdict = same_text = 0
    for n in range(len(items)):
        runs = replies[n :: len(items)]
        verdicts = [parse_verdict(r) for r in runs]
        same_verdict += all(verdicts) and len({v.verdict for v in verdicts if v}) == 1
        same_text += len({r.content for r in runs}) == 1
    return {
        "passed": same_verdict == len(items),
        "items": len(items),
        "repeats": cfg.repeats,
        "same_verdict": same_verdict,
        "same_content": same_text,
    }


def check_garbage(
    client: httpx.Client, cfg: Config, known: list[dict[str, str]], seen: list[Reply]
) -> dict[str, Any]:
    """Known answers, and a scan of every reply the checks received."""
    replies = send_all(client, cfg, [(k["question"], {}) for k in known], 8)
    seen += replies
    wrong = [
        {"question": k["question"], "content": r.content[:200], "error": r.error}
        for k, r in zip(known, replies, strict=True)
        if k["answer"].lower() not in r.content.lower()
    ]
    broken = []
    for reply in seen:
        for part in (reply.content, reply.reasoning):
            if why := garbled(part):
                broken.append({"why": why, "text": part[:200]})
        if not reply.error and reply.finish_reason == "stop" and not reply.content.strip():
            broken.append({"why": "empty content", "text": reply.reasoning[:200]})
    return {
        "passed": not wrong and not broken,
        "known_correct": len(known) - len(wrong),
        "known_total": len(known),
        "replies_scanned": len(seen),
        "garbled": broken[:5],
        "garbled_count": len(broken),
        "wrong": wrong[:5],
    }


def run_checks(client: httpx.Client, cfg: Config) -> dict[str, Any]:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    statements, seen = data["statements"], list[Reply]()
    steps: dict[str, Callable[[], dict[str, Any]]]
    if cfg.thinking_switch:
        off, on = THINKING_OFF, THINKING_ON
        steps = {
            "json_schema": lambda: check_schema(
                client, cfg, statements, seen, off, reasoning=False
            ),
            "json_schema_thinking": lambda: check_schema(client, cfg, statements, seen, on),
            "thinking_switch": lambda: check_switch(client, cfg, data["reasoning"], seen),
            "repeatability": lambda: check_repeat(client, cfg, statements, seen, off),
            "repeatability_thinking": lambda: check_repeat(client, cfg, statements, seen, on),
        }
    else:
        steps = {
            "json_schema": lambda: check_schema(client, cfg, statements, seen),
            "reasoning_effort": lambda: check_effort(client, cfg, data["reasoning"], seen),
            "repeatability": lambda: check_repeat(client, cfg, statements, seen),
        }
    # Last: it scans the replies of the others.
    steps["garbled_output"] = lambda: check_garbage(client, cfg, data["known"], seen)
    checks = {}
    for name, step in steps.items():
        print(f"[{cfg.label}] {name} ...", file=sys.stderr, flush=True)
        checks[name] = step()
    return checks


def measure_perf(client: httpx.Client, cfg: Config) -> list[dict[str, Any]]:
    task = "\nWrite a detailed report of at least 600 words on the anomalies."

    def send(prompt: str) -> Sent:
        reply = chat(client, cfg, prompt, max_tokens=cfg.max_tokens)
        if reply.error:
            raise ValueError(reply.error)
        # Stopping at max_tokens is expected here, so it does not count as truncation.
        return Sent(1, tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens)

    probe = chat(client, cfg, build_prefill_prompt(200, 0), max_tokens=1)
    if probe.error:
        raise RuntimeError(probe.error)
    per_line = probe.prompt_tokens / 200
    seed = cfg.first_seed
    grid = []
    for target in cfg.prompt_tokens:
        lines = lines_for_tokens(target, per_line, overhead_tokens=96)
        for workers in cfg.concurrencies:
            requests = max(4, workers * 2)
            payloads = []
            for _ in range(cfg.repeats):
                # Every prompt differs from the first line on, so no prefix is cached.
                batch = [build_prefill_prompt(lines, seed + i) + task for i in range(requests)]
                seed += requests
                payloads.append(batch)
            print(f"[{cfg.label}] {target} tokens, {workers} in flight ...", file=sys.stderr)
            keys = {"prompt_tokens": target, "in_flight": workers, "requests": requests}
            try:
                grid.append({**keys, **measure_cell(send, payloads, workers)})
            except (ValueError, httpx.HTTPError) as exc:
                grid.append({**keys, "error": str(exc)[:300]})
    return grid


def run(mode: str, cfg: Config, out_dir: Path, client: httpx.Client) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": cfg.label,
        "mode": mode,
        "model": cfg.model,
        "config": asdict(cfg),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "identity": identity.server_identity(client, cfg.base_url, cfg.model, cfg.container),
        "memory_before": memory_snapshot(None),
        "gpu_memory_mib": identity.gpu_memory_mib(cfg.container),
    }
    if mode == "checks":
        result["checks"] = run_checks(client, cfg)
    else:
        result["grid"] = measure_perf(client, cfg)
    result["memory_after"] = memory_snapshot(None)
    result["gpu_memory_mib_after"] = identity.gpu_memory_mib(cfg.container)
    write_json(result, out_dir)
    return result


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("mode", choices=["checks", "perf"])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--label", required=True, help="result file name")
    parser.add_argument("--container", required=True, help="server container name")
    parser.add_argument("--concurrencies", type=_ints, default=[1, 8, 24])
    parser.add_argument("--prompt-tokens", type=_ints, default=[1000, 8000])
    parser.add_argument("--max-tokens", type=int, default=512, help="output length in perf")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--first-seed", type=int, default=0, help="change it so a later run sends uncached prompts"
    )
    parser.add_argument(
        "--thinking-switch",
        action="store_true",
        help="the model turns reasoning on and off instead of taking effort levels",
    )
    parser.add_argument("--out", type=Path, default=Path("bench/results"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = vars(build_parser().parse_args(argv))
    mode, out_dir = args.pop("mode"), args.pop("out")
    cfg = Config(**args)
    client = httpx.Client(timeout=cfg.timeout_s, limits=httpx.Limits(max_connections=None))
    result = run(mode, cfg, out_dir, client)
    if mode == "perf":
        print(json.dumps(result["grid"], indent=2))
        return 0 if not any("error" in cell for cell in result["grid"]) else 1
    for name, check in result["checks"].items():
        print(f"{name:18} {'pass' if check['passed'] else 'FAIL'}")
    return 0 if all(c["passed"] for c in result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
