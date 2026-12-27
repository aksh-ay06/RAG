"""Shared by the notebooks: makes ``src`` importable, and calls the running API.

Connections come from the same settings as the application (``.env`` or environment
variables), whose defaults match the ports that compose.yml publishes on localhost.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Iterator, Optional

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.getLogger().setLevel(logging.WARNING)

from src.config import get_settings  # noqa: E402

settings = get_settings()
API = os.environ.get("RAG_API_URL", "http://localhost:8000") + "/api/v1"
TIMEOUT = httpx.Timeout(420, connect=5)  # an answer takes a minute or more on a CPU, after up to two in the queue


def _headers(key: Optional[str]) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}


def show_health() -> None:
    """The API checks its own dependencies, so this covers all of them."""
    try:
        health = httpx.get(f"{API}/health", timeout=15).raise_for_status().json()
    except httpx.HTTPError as e:
        print(f"The API is not answering ({type(e).__name__}). Start it with: docker compose up -d")
        return
    print(f"API: {health['status']}")
    for name, service in health["services"].items():
        print(f"  {name:<16} {service['status']:<10} {service['message']}")


def post(path: str, body: dict, key: Optional[str] = None) -> httpx.Response:
    return httpx.post(f"{API}{path}", json=body, headers=_headers(key), timeout=TIMEOUT)


def ask(query: str, key: Optional[str] = None, **options) -> dict:
    response = post("/ask", {"query": query, **options}, key)
    if response.is_error:
        raise RuntimeError(f"HTTP {response.status_code}: {response.json().get('detail')}")
    return response.json()


def stream(query: str, key: Optional[str] = None, **options) -> Iterator[dict]:
    """The events of /stream, ending with the one that has ``done``."""
    with httpx.stream(
        "POST", f"{API}/stream", json={"query": query, **options}, headers=_headers(key), timeout=TIMEOUT
    ) as response:
        if response.is_error:
            raise RuntimeError(f"HTTP {response.status_code}: {response.read().decode()}")
        for line in response.iter_lines():
            if line.startswith("data: "):
                yield json.loads(line.removeprefix("data: "))


def show_answer(response: dict) -> None:
    print(response["answer"])
    if response["answered"]:
        print("\nSources:", *response["sources"], sep="\n  ")
    else:
        print(f"\nNo answer, because: {response['no_answer_reason']}")
