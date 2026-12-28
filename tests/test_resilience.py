"""Fault injection: each dependency failure produces the documented behaviour.

| Fault                         | Expected                                      |
|-------------------------------|-----------------------------------------------|
| OpenSearch down               | 503 (never "no results")                      |
| Ollama unreachable            | 503                                           |
| Ollama stream cut short       | error event, not a truncated "done" answer    |
| Embeddings missing / failing  | BM25 answer, search_mode reports "bm25"       |
| Redis failing                 | request succeeds; circuit breaker skips Redis |
| Langfuse failing              | request succeeds; caller errors propagate     |
| Dependency hangs on /health   | reported unhealthy within the check timeout   |
"""

import asyncio
import json
import os
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError
from src.dependencies import (
    get_cache_client,
    get_database,
    get_embeddings_service,
    get_langfuse_tracer,
    get_ollama_client,
    get_opensearch_client,
    get_reranker,
    get_settings,
)
from src.exceptions import OllamaConnectionError, SearchUnavailableError
from src.routers import hybrid_search, ping
from src.routers.ask import ask_router, stream_router
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.cache.client import CacheClient, CircuitBreaker
from src.services.langfuse.client import LangfuseTracer
from src.services.langfuse.tracer import RAGTracer
from src.services.opensearch.client import OpenSearchClient

from tests.factories import with_llm_limits

PAYLOAD = {"query": "What is attention?", "top_k": 1, "use_hybrid": True}
HIT = {"arxiv_id": "2301.00001", "chunk_text": "Attention is all you need."}


# ---------------------------------------------------------------------------
# App with injectable fakes
# ---------------------------------------------------------------------------


def fake_langfuse():
    tracer = MagicMock()

    @contextmanager
    def noop(*args, **kwargs):
        yield None

    tracer.trace_rag_request = noop
    tracer.create_span.return_value = None
    return tracer


def fake_opensearch(hits=(HIT,), error: Exception = None):
    client = MagicMock()
    if error:
        client.search_unified.side_effect = error
    else:
        client.search_unified.return_value = {"hits": list(hits), "total": len(hits)}
    return client


def fake_ollama(answer="Answer.", error: Exception = None, stream_tokens=("Hi",), stream_completes=True):
    ollama = AsyncMock()
    with_llm_limits(ollama)
    if error:
        ollama.generate.side_effect = error
    else:
        ollama.generate.return_value = {"response": answer}

    async def stream(**kwargs):
        for token in stream_tokens:
            yield {"response": token}
        if stream_completes:
            yield {"done": True}

    ollama.generate_stream = stream
    return ollama


def fake_embeddings(error: Exception = None):
    embeddings = AsyncMock()
    if error:
        embeddings.embed_query.side_effect = error
    else:
        embeddings.embed_query.return_value = [0.1] * 4
    return embeddings


def make_app(opensearch=None, ollama=None, embeddings="default", cache=None, langfuse=None) -> FastAPI:
    app = FastAPI()
    for router in (ask_router, stream_router, hybrid_search.router):
        app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_opensearch_client] = lambda: opensearch or fake_opensearch()
    app.dependency_overrides[get_ollama_client] = lambda: ollama or fake_ollama()
    app.dependency_overrides[get_embeddings_service] = lambda: fake_embeddings() if embeddings == "default" else embeddings
    app.dependency_overrides[get_cache_client] = lambda: cache
    app.dependency_overrides[get_langfuse_tracer] = lambda: langfuse or fake_langfuse()
    return app


async def post(app, path, payload=PAYLOAD):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(f"/api/v1{path}", json=payload)


def sse_events(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


# ---------------------------------------------------------------------------
# Search outages
# ---------------------------------------------------------------------------


def test_opensearch_client_raises_instead_of_returning_empty():
    settings = SimpleNamespace(
        opensearch=SimpleNamespace(index_name="i", chunk_index_suffix="c", use_ssl=False, timeout_seconds=1)
    )
    client = OpenSearchClient(host="http://opensearch.invalid:9200", settings=settings)
    client.client = MagicMock()
    client.client.search.side_effect = ConnectionError("connection refused")

    with pytest.raises(SearchUnavailableError):
        client.search_unified(query="q", use_hybrid=False)


@pytest.mark.parametrize("path", ["/ask", "/stream"])
async def test_search_outage_is_503_not_empty_answer(path):
    app = make_app(opensearch=fake_opensearch(error=SearchUnavailableError("down")))

    response = await post(app, path)

    assert response.status_code == 503
    assert "Search is temporarily unavailable" in response.json()["detail"]


async def test_hybrid_search_endpoint_outage_is_503():
    app = make_app(opensearch=fake_opensearch(error=SearchUnavailableError("down")))

    response = await post(app, "/hybrid-search/", {"query": "attention"})

    assert response.status_code == 503


async def test_genuinely_empty_results_are_still_200():
    app = make_app(opensearch=fake_opensearch(hits=()))

    response = await post(app, "/ask")

    assert response.status_code == 200
    assert response.json()["chunks_used"] == 0


# ---------------------------------------------------------------------------
# LLM outages
# ---------------------------------------------------------------------------


async def test_llm_unreachable_is_503():
    app = make_app(ollama=fake_ollama(error=OllamaConnectionError("refused")))

    response = await post(app, "/ask")

    assert response.status_code == 503
    assert "language model" in response.json()["detail"]


async def test_unexpected_error_is_500_with_generic_message():
    app = make_app(ollama=fake_ollama(error=ValueError("bug")))

    response = await post(app, "/ask")

    assert response.status_code == 500
    assert "bug" not in response.text  # internals are not leaked


async def test_stream_cut_short_reports_error_instead_of_partial_answer():
    cache = AsyncMock()
    cache.find_cached_response.return_value = None
    app = make_app(ollama=fake_ollama(stream_tokens=("Partial",), stream_completes=False), cache=cache)

    response = await post(app, "/stream")

    final = sse_events(response.text)[-1]
    assert "error" in final and final["done"] is True
    assert "answer" not in final
    cache.store_response.assert_not_awaited()  # a truncated answer is never cached


async def test_stream_uses_event_stream_content_type():
    response = await post(make_app(), "/stream")

    assert response.headers["content-type"].startswith("text/event-stream")


# ---------------------------------------------------------------------------
# Embeddings degrade to BM25
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("embeddings", [None, fake_embeddings(error=RuntimeError("Jina down"))])
async def test_missing_or_failing_embeddings_fall_back_to_bm25(embeddings):
    opensearch = fake_opensearch()
    app = make_app(opensearch=opensearch, embeddings=embeddings)

    response = await post(app, "/ask")

    assert response.status_code == 200
    assert response.json()["search_mode"] == "bm25"  # reports what actually ran
    assert opensearch.search_unified.call_args.kwargs["use_hybrid"] is False


# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def cache_with_failing_redis(clock: Clock) -> tuple[CacheClient, AsyncMock]:
    redis = AsyncMock()
    redis.get.side_effect = ConnectionError("redis down")
    settings = SimpleNamespace(ttl_hours=1, session_ttl_hours=1, session_max_messages=10, circuit_breaker_cooldown_seconds=30)
    cache = CacheClient(redis, settings)
    cache.breaker = cache.state_breaker = CircuitBreaker(30, clock=clock)  # one instance: shared breaker
    return cache, redis


async def test_redis_failure_fails_open_and_opens_breaker():
    clock = Clock()
    cache, redis = cache_with_failing_redis(clock)

    assert await cache.corpus_generation() is None
    assert await cache.get_session_history("s") == []
    assert redis.get.await_count == 1  # second call skipped: breaker open

    clock.now += 31
    await cache.corpus_generation()
    assert redis.get.await_count == 2  # retried after cooldown


async def test_ask_succeeds_with_failing_cache():
    clock = Clock()
    cache, _ = cache_with_failing_redis(clock)
    app = make_app(cache=cache)

    response = await post(app, "/ask")

    assert response.status_code == 200


async def test_cache_key_changes_with_corpus_generation():
    request = AskRequest(query="q")

    assert CacheClient._generate_cache_key(request, 1) != CacheClient._generate_cache_key(request, 2)


async def test_answers_cached_before_reindex_are_not_served_after():
    store: dict = {}
    redis = AsyncMock()
    redis.get.side_effect = lambda key: store.get(key)
    redis.set.side_effect = lambda key, value, ex=None: store.__setitem__(key, value) or True
    settings = SimpleNamespace(ttl_hours=1, session_ttl_hours=1, session_max_messages=10, circuit_breaker_cooldown_seconds=30)
    cache = CacheClient(redis, settings)
    request = AskRequest(query="q")
    response = AskResponse(query="q", answer="old", sources=[], chunks_used=0, search_mode="bm25")

    await cache.store_response(request, response, generation=await cache.corpus_generation())
    assert (await cache.find_cached_response(request, generation=await cache.corpus_generation())).answer == "old"

    store["rag:corpus_generation"] = "1"  # indexing bumped the generation

    assert await cache.find_cached_response(request, generation=await cache.corpus_generation()) is None


# ---------------------------------------------------------------------------
# Tracing must never change request outcomes
# ---------------------------------------------------------------------------


def test_trace_context_propagates_caller_errors_when_langfuse_enabled():
    """Regression: catching at the yield turned caller errors (e.g. a 503) into
    'generator didn't stop after throw()'."""
    tracer = LangfuseTracer.__new__(LangfuseTracer)
    tracer.client = MagicMock()

    with pytest.raises(HTTPException) as raised:
        with tracer.trace_rag_request(query="q"):
            raise HTTPException(status_code=503, detail="Search is temporarily unavailable")
    assert raised.value.status_code == 503


def test_failing_langfuse_trace_creation_does_not_fail_request():
    tracer = LangfuseTracer.__new__(LangfuseTracer)
    tracer.client = MagicMock()
    tracer.client.trace.side_effect = RuntimeError("langfuse down")

    with tracer.trace_rag_request(query="q") as trace:
        assert trace is None


def test_embedding_span_records_failure():
    langfuse = MagicMock()
    span = MagicMock()
    langfuse.create_span.return_value = span

    with RAGTracer(langfuse, record_text=True).trace_embedding(None, "q") as outcome:
        outcome.fail(RuntimeError("Jina down"))

    output = langfuse.update_span.call_args.kwargs["output"]
    assert output["success"] is False and "Jina down" in output["error"]


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------


def unreachable_database(monkeypatch):
    from src.db import factory

    url = "postgresql+psycopg2://u:p@127.0.0.1:1/db"
    settings = SimpleNamespace(
        postgres_database_url=url, postgres_echo_sql=False, postgres_pool_size=1, postgres_max_overflow=0
    )
    monkeypatch.setattr(factory, "get_settings", lambda: settings)
    return factory.make_database


async def test_api_starts_and_reports_health_without_postgres(monkeypatch):
    database = unreachable_database(monkeypatch)(connect=False)  # as in main.lifespan
    app = health_app(opensearch_health=lambda: True)
    app.dependency_overrides[get_database] = lambda: database

    body = await get_health(app)

    assert body["services"]["database"]["status"] == "unhealthy"
    assert body["services"]["opensearch"]["status"] == "healthy"
    assert body["status"] == "degraded"


def test_ingestion_still_fails_fast_without_postgres(monkeypatch):
    with pytest.raises(OperationalError):
        unreachable_database(monkeypatch)()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def health_app(opensearch_health, ollama_health=None, redis_ping=None, reranker=object(), reranker_enabled=True):
    app = FastAPI()
    app.include_router(ping.router, prefix="/api/v1")
    database = MagicMock()

    @contextmanager
    def session():
        yield MagicMock()

    database.get_session = session
    opensearch = MagicMock()
    opensearch.health_check.side_effect = opensearch_health
    opensearch.get_index_stats.return_value = {"index_name": "i", "document_count": 3}
    ollama = AsyncMock()
    ollama.health_check.return_value = ollama_health or {"status": "healthy", "message": "ok"}
    cache = MagicMock()
    cache.redis.ping = redis_ping or AsyncMock(return_value=True)

    app.dependency_overrides[get_settings] = lambda: SimpleNamespace(
        app_version="1", environment="test", service_name="rag", reranker=SimpleNamespace(enabled=reranker_enabled)
    )
    app.dependency_overrides[get_reranker] = lambda: reranker
    app.dependency_overrides[get_database] = lambda: database
    app.dependency_overrides[get_opensearch_client] = lambda: opensearch
    app.dependency_overrides[get_ollama_client] = lambda: ollama
    app.dependency_overrides[get_cache_client] = lambda: cache
    return app


async def get_health(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return (await client.get("/api/v1/health")).json()


async def test_hanging_dependency_is_reported_within_timeout(monkeypatch):
    monkeypatch.setattr(ping, "CHECK_TIMEOUT_SECONDS", 0.2)

    def hang():
        time.sleep(1)
        return True

    started = time.monotonic()
    body = await get_health(health_app(opensearch_health=hang))

    assert time.monotonic() - started < 1.0
    assert body["services"]["opensearch"]["status"] == "unhealthy"
    assert body["status"] == "degraded"


async def test_redis_outage_does_not_degrade_health():
    body = await get_health(health_app(opensearch_health=lambda: True, redis_ping=AsyncMock(side_effect=ConnectionError("down"))))

    assert body["services"]["redis"]["status"] == "unhealthy"
    assert body["status"] == "ok"


async def test_missing_relevance_check_degrades_health():
    """Answers continue without it, so health is the only place its absence shows."""
    body = await get_health(health_app(opensearch_health=lambda: True, reranker=None))

    assert body["services"]["relevance_check"]["status"] == "unhealthy"
    assert body["status"] == "degraded"


async def test_relevance_check_turned_off_on_purpose_is_not_a_fault():
    body = await get_health(health_app(opensearch_health=lambda: True, reranker=None, reranker_enabled=False))

    assert body["services"]["relevance_check"]["status"] == "disabled"
    assert body["status"] == "ok"


# ---------------------------------------------------------------------------
# arXiv rate limit and disk cleanup
# ---------------------------------------------------------------------------


async def test_concurrent_arxiv_requests_are_spaced_by_the_rate_limit():
    from src.services.arxiv.client import ArxivClient

    client = ArxivClient(SimpleNamespace(rate_limit_delay=0.1))
    starts = []

    async def request():
        await client._throttle()
        starts.append(time.monotonic())

    await asyncio.gather(*(request() for _ in range(4)))

    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert all(gap >= 0.09 for gap in gaps), gaps


async def test_throttle_survives_a_new_event_loop():
    """Airflow tasks may reuse a client across asyncio.run() calls."""
    from src.services.arxiv.client import ArxivClient

    client = ArxivClient(SimpleNamespace(rate_limit_delay=0))
    await client._throttle()
    await asyncio.to_thread(asyncio.run, client._throttle())


def test_pdf_cache_cleanup_removes_only_old_files(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "airflow" / "dags"))
    from arxiv_ingestion.cleanup import remove_old_files

    now = time.time()
    old_pdf, new_pdf, old_part = tmp_path / "old.pdf", tmp_path / "new.pdf", tmp_path / "x.pdf.part"
    for path in (old_pdf, new_pdf, old_part):
        path.write_bytes(b"%PDF")
    for path in (old_pdf, old_part):
        os.utime(path, (now - 40 * 86400, now - 40 * 86400))

    assert remove_old_files(tmp_path, "*.pdf", 30, now) == 1
    assert remove_old_files(tmp_path, "*.part", 1, now) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["new.pdf"]


# ---------------------------------------------------------------------------
# /stream tracing
# ---------------------------------------------------------------------------


class RecordingLangfuse:
    """Langfuse fake that records which trace each span belongs to and whether the trace was closed."""

    def __init__(self):
        self.trace = object()
        self.spans = []
        self.closed_with = "open"

    @contextmanager
    def trace_rag_request(self, **kwargs):
        try:
            yield self.trace
        except BaseException as e:
            self.closed_with = type(e).__name__
            raise
        else:
            self.closed_with = None

    def create_span(self, trace, name, **kwargs):
        self.spans.append((name, trace))
        return None

    def update_span(self, *args, **kwargs):
        pass


async def test_stream_traces_retrieval_and_generation_in_one_trace():
    langfuse = RecordingLangfuse()
    app = make_app(langfuse=langfuse)

    await post(app, "/stream")

    names = {name for name, trace in langfuse.spans if trace is langfuse.trace}
    assert {"search_retrieval", "llm_generation"} <= names
    assert langfuse.closed_with is None  # closed normally once the stream ended


async def test_stream_trace_is_closed_when_retrieval_fails():
    langfuse = RecordingLangfuse()
    app = make_app(opensearch=fake_opensearch(error=SearchUnavailableError("down")), langfuse=langfuse)

    response = await post(app, "/stream")

    assert response.status_code == 503
    assert langfuse.closed_with == "SearchUnavailableError"
