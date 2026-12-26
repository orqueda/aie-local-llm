"""What exactly was measured: image, engine version, model revision, flags, load time, memory.

Every lookup is best effort: a failure is recorded in the result instead of stopping a run.
The container's environment is never read, so tokens cannot end up in a result file.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from bench.aux_formats import root_url

_READY_LINE = "Application startup complete"


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])} failed: {proc.stderr.strip()[:300]}")
    # `docker logs` replays the container's stderr on stderr.
    return proc.stdout + (proc.stderr if cmd[:2] == ["docker", "logs"] else "")


def redact_flags(flags: list[str]) -> list[str]:
    """Hide the values of any flag whose name mentions a key, token or secret."""
    secret = re.compile(r"^--[\w-]*(api[-_]?key|hf[-_]token|secret|password)[\w-]*", re.I)
    out: list[str] = []
    hide_next = False
    for flag in flags:
        if hide_next:
            out.append("<redacted>")
            hide_next = False
        elif secret.match(flag):
            name, sep, _ = flag.partition("=")
            out.append(f"{name}=<redacted>" if sep else flag)
            hide_next = not sep
        else:
            out.append(flag)
    return out


def _parse_time(text: str) -> datetime:
    """RFC 3339 with Docker's nanoseconds, which ``datetime`` cannot read."""
    return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", text))


def load_seconds(started_at: str, logs: str) -> float | None:
    """Seconds from container start to the server's ready line, from ``docker logs -t``."""
    for line in logs.splitlines():
        if _READY_LINE in line:
            ready = _parse_time(line.split(" ", 1)[0])
            return round((ready - _parse_time(started_at)).total_seconds(), 1)
    return None


def model_revision(model: str, flags: list[str]) -> dict[str, str | None]:
    if "--revision" in flags[:-1]:
        return {"revision": flags[flags.index("--revision") + 1], "source": "--revision"}
    hub = Path(os.getenv("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
    ref = hub / f"models--{model.replace('/', '--')}" / "refs" / "main"
    if ref.is_file():
        return {"revision": ref.read_text().strip(), "source": "local cache refs/main"}
    return {"revision": None, "source": None}


def server_identity(
    client: httpx.Client, base_url: str, model: str, container: str
) -> dict[str, Any]:
    identity: dict[str, Any] = {"container": container}
    errors: list[str] = []
    flags: list[str] = []
    try:
        fmt = "{{json .Config.Image}}\n{{json .Config.Cmd}}\n{{json .State.StartedAt}}"
        image, cmd, started_at = map(
            json.loads, _run(["docker", "inspect", "--format", fmt, container]).splitlines()
        )
        flags = redact_flags(cmd or [])
        identity["image"] = image
        identity["image_digest"] = image.partition("@")[2] or None
        identity["server_flags"] = flags
        identity["load_seconds"] = load_seconds(
            started_at, _run(["docker", "logs", "--timestamps", container])
        )
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        errors.append(str(exc)[:300])
    try:
        response = client.get(f"{root_url(base_url)}/version", timeout=10)
        response.raise_for_status()
        identity["vllm_version"] = response.json()["version"]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        errors.append(f"version: {exc}"[:300])
    served = flags[0] if flags and not flags[0].startswith("-") else model
    identity["model_revision"] = model_revision(served, flags)
    if errors:
        identity["errors"] = errors
    return identity


_DRAFT_COUNTERS = {
    "drafted": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
}


def draft_counters(client: httpx.Client, base_url: str) -> dict[str, float] | None:
    """Speculative-decoding token counters from ``/metrics``; ``None`` without a draft model."""
    try:
        response = client.get(f"{root_url(base_url)}/metrics", timeout=10)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    totals: dict[str, float] = {}
    for line in response.text.splitlines():
        for key, name in _DRAFT_COUNTERS.items():
            if line.startswith((name + "{", name + " ")):
                totals[key] = totals.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
    return totals if len(totals) == len(_DRAFT_COUNTERS) else None


def draft_acceptance(
    before: dict[str, float] | None, after: dict[str, float] | None
) -> dict[str, float] | None:
    """Tokens drafted and accepted between two readings of ``draft_counters``."""
    if not after:
        return None
    base = before or {}
    drafted = after["drafted"] - base.get("drafted", 0.0)
    accepted = after["accepted"] - base.get("accepted", 0.0)
    if drafted <= 0:
        return None
    return {
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "acceptance_rate": round(accepted / drafted, 4),
    }


def gpu_memory_mib(container: str) -> int | None:
    """GPU memory held by the container's processes (``docker stats`` does not include it)."""
    try:
        pids = {
            line.strip()
            for line in _run(["docker", "top", container, "-eo", "pid"]).splitlines()[1:]
        }
        rows = _run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
        ).splitlines()
        used = [int(mem) for pid, mem in (r.split(", ") for r in rows if r) if pid in pids]
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
        return None
    return sum(used) if used else None
