"""OllamaClient: the HTTP requests it sends and how it reports failures."""

import json
from types import SimpleNamespace

import httpx
import pytest
from src.exceptions import OllamaConnectionError, OllamaException
from src.services.ollama import client as ollama_module
from src.services.ollama.client import OllamaClient
from src.services.rag.service import RAGService


def make_client(monkeypatch, handler) -> OllamaClient:
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        ollama_module.httpx, "AsyncClient", lambda *a, **kw: real_async_client(transport=httpx.MockTransport(handler))
    )
    return OllamaClient(
        SimpleNamespace(
            ollama_host="http://ollama.test",
            ollama_timeout=1,
            ollama_health_timeout=1,
            ollama_temperature=0.2,
            ollama_top_p=0.5,
            ollama_num_ctx=4096,
            ollama_max_answer_tokens=512,
            ollama_model="llama3.2:1b",
            ollama_allowed_models=[],
            ollama_max_concurrent=1,
            ollama_max_waiting=1,
            ollama_queue_timeout=5,
        )
    )


async def test_rag_service_sends_sampling_parameters_under_options(monkeypatch):
    """Ollama ignores top-level "temperature"; it must be inside "options"."""
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"response": "answer", "done": True})

    llm = make_client(monkeypatch, handler)
    service = RAGService(opensearch=None, embeddings=None, llm=llm, cache=None, tracer=_null_tracer())
    request = SimpleNamespace(model="llama3.2:1b")

    answer = await service.generate(request, "THE PROMPT")

    assert answer == "answer"
    assert sent["prompt"] == "THE PROMPT"
    assert sent["options"] == {"temperature": 0.2, "top_p": 0.5, "num_ctx": 4096, "num_predict": 512}
    assert "temperature" not in sent


async def test_stream_yields_parsed_chunks_and_skips_garbage(monkeypatch):
    body = '{"response": "Hel"}\nnot json\n{"response": "lo"}\n{"done": true}\n'
    llm = make_client(monkeypatch, lambda request: httpx.Response(200, text=body))

    chunks = [chunk async for chunk in llm.generate_stream(model="m", prompt="p")]

    assert chunks == [{"response": "Hel"}, {"response": "lo"}, {"done": True}]


async def test_unreachable_server_raises_connection_error(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    llm = make_client(monkeypatch, refuse)

    with pytest.raises(OllamaConnectionError):
        await llm.generate(model="m", prompt="p")


async def test_http_error_status_raises(monkeypatch):
    llm = make_client(monkeypatch, lambda request: httpx.Response(500))

    with pytest.raises(OllamaException):
        await llm.generate(model="m", prompt="p")


def _null_tracer():
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from src.services.langfuse.tracer import RAGTracer

    langfuse = MagicMock()
    langfuse.create_span.return_value = None

    @contextmanager
    def noop(*args, **kwargs):
        yield None

    langfuse.trace_rag_request = noop
    return RAGTracer(langfuse)
