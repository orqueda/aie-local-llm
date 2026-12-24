import os

import httpx

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:9100")


def list_models() -> list[str]:
    response = httpx.get(f"{API_BASE_URL}/v1/models", timeout=10)
    response.raise_for_status()
    return [m["id"] for m in response.json()["data"]]


def chat(model: str, messages: list[dict]) -> dict:
    payload = {"model": model, "messages": messages}
    response = httpx.post(f"{API_BASE_URL}/v1/chat/completions", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()
