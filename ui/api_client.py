import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

# The same file the gateway reads, so that both know the key.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:9100")
# The roles this page can talk to; the others take documents or images.
UI_ROLES = ("chat", "decision")


def _headers() -> dict[str, str]:
    key = os.getenv("GATEWAY_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _checked(response: httpx.Response) -> Any:
    """The answer, or the gateway's own words for why there is none."""
    if response.is_error:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = f"HTTP {response.status_code}"
        raise httpx.HTTPError(message)
    return response.json()


def list_models() -> dict[str, str]:
    """Running chat and decision models: name to role."""
    response = httpx.get(f"{API_BASE_URL}/v1/models", headers=_headers(), timeout=10)
    return {
        m["id"]: m["role"]
        for m in _checked(response)["data"]
        if m["status"] == "running" and m["role"] in UI_ROLES
    }


def _post(path: str, payload: dict[str, Any]) -> Any:
    response = httpx.post(f"{API_BASE_URL}{path}", json=payload, headers=_headers(), timeout=120)
    return _checked(response)


def chat(model: str, messages: list[dict[str, str]]) -> str:
    body = _post("/v1/chat/completions", {"model": model, "messages": messages})
    return str(body["choices"][0]["message"]["content"] or "")


def decide(model: str, state: str, question: dict[str, Any]) -> Any:
    payload = {"model": model, "state": state, "questions": {"answer": question}}
    return _post("/v1/systemone", payload)["answers"]["answer"]
