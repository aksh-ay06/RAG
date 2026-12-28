"""Document-level access control: who can see what, and what must never leak."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from src.auth import ANONYMOUS, Principal, authenticate, hash_api_key
from src.config import AuthSettings
from src.dependencies import get_cache_client, get_ollama_client
from src.exceptions import InvalidCredentials, PaperNotFound
from src.repositories.paper import PaperRepository
from src.routers import hybrid_search
from src.routers.ask import stream_router
from src.schemas.api.ask import AskRequest
from src.schemas.arxiv.paper import PaperCreate
from src.services import access
from src.services.cache.client import CORPUS_GENERATION_KEY, CacheClient
from src.services.indexing.hybrid_indexer import HybridIndexingService

from tests.factories import api_paper, sqlite_session, stored
from tests.test_ask_router_session import (
    make_app,
    make_fake_cache,
    make_fake_embeddings,
    make_fake_langfuse,
    make_fake_ollama,
    make_fake_opensearch,
)
from tests.test_hybrid_pagination import EMBEDDING, make_client, sent_body
from tests.test_index_watermark import add_paper
from tests.test_redis_roles import SETTINGS, fake_redis

ROOT = Path(__file__).resolve().parent.parent
ALICE = Principal(user="alice", groups=frozenset({"research"}))


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


@pytest.fixture
def auth():
    return AuthSettings(api_keys={hash_api_key("alice-key"): {"user": "alice", "groups": ["research"]}})


def test_valid_key_gives_the_configured_identity(auth):
    assert authenticate("Bearer alice-key", auth) == ALICE


def test_no_credentials_is_anonymous_and_public_only(auth):
    assert authenticate(None, auth) == ANONYMOUS
    assert ANONYMOUS.readable_groups == ["public"]


@pytest.mark.parametrize("header", ["Bearer wrong", "Bearer ", "alice-key", "Basic alice-key"])
def test_bad_credentials_are_rejected_not_downgraded(auth, header):
    with pytest.raises(InvalidCredentials):
        authenticate(header, auth)


def test_ingestion_code_does_not_need_fastapi():
    """The Airflow image does not install it, and the search client uses src.auth."""
    code = "import sys; sys.modules['fastapi'] = None; import src.services.indexing.factory, src.services.access"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def group_filters(query: dict) -> list:
    return [f["terms"]["allowed_groups"] for f in query["bool"]["filter"] if "allowed_groups" in f.get("terms", {})]


def test_both_halves_of_hybrid_search_are_filtered():
    """Regression: filters were only on the keyword half, so the vector half ignored them."""
    client = make_client()

    client.search_unified(query="q", query_embedding=EMBEDDING, categories=["cs.AI"], groups=["research"])

    keyword, vector = sent_body(client)["query"]["hybrid"]["queries"]
    vector_filter = vector["knn"]["embedding"]["filter"]
    assert group_filters(keyword) == group_filters(vector_filter) == [["public", "research"]]
    assert {"terms": {"categories": ["cs.AI"]}} in vector_filter["bool"]["filter"]


@pytest.mark.parametrize(
    "search",
    [
        lambda c: c.search_unified(query="q", use_hybrid=False),
        lambda c: c.search_unified(query="q", query_embedding=EMBEDDING),
        lambda c: c.search_papers(query="q"),
        lambda c: c.search_chunks_vector(EMBEDDING),
        lambda c: c.search_chunks_hybrid(query="q", query_embedding=EMBEDDING),
    ],
)
def test_forgetting_the_groups_searches_public_documents_only(search):
    client = make_client()

    search(client)

    body = str(sent_body(client))
    assert body.count("'allowed_groups': ['public']") == (2 if "hybrid" in body else 1)


def test_document_without_groups_is_readable_by_no_one():
    chunk = MagicMock()
    assert HybridIndexingService._chunk_document(chunk, {"arxiv_id": "p"}, "m")["allowed_groups"] == []


# ---------------------------------------------------------------------------
# Cache and sessions
# ---------------------------------------------------------------------------


def test_cached_answers_are_not_shared_between_groups():
    request = AskRequest(query="q")

    def key(groups):
        return CacheClient._generate_cache_key(request, 0, groups)

    assert key(["research"]) != key(None)
    assert key(["research"]) != key(["legal"])
    assert key(["a", "b"]) == key(["b", "a"])


def test_a_session_id_only_opens_its_owners_conversation():
    demoted = Principal(user="alice")
    owners = [ALICE, demoted, Principal(user="bob", groups=ALICE.groups), ANONYMOUS]

    assert len({CacheClient._session_key("s", owner.session_owner) for owner in owners}) == 4


@pytest.mark.parametrize("session_id", ["abc:def", "a b", "", "x" * 129])
def test_session_id_cannot_address_another_owners_key(session_id):
    with pytest.raises(ValidationError):
        AskRequest(query="q", session_id=session_id)


# ---------------------------------------------------------------------------
# Changing access
# ---------------------------------------------------------------------------


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


@pytest.fixture
def bumps(monkeypatch):
    bump = MagicMock(return_value=True)
    monkeypatch.setattr(access, "bump_corpus_generation", bump)
    return bump


def test_change_reaches_database_index_and_cache(session, bumps):
    paper = add_paper(session, "p1")
    PaperRepository(session).mark_indexed(paper.id, paper.version)
    session.commit()
    opensearch = MagicMock()

    access.set_paper_access(session, opensearch, SimpleNamespace(), "p1", ["legal", " research ", "legal"])

    assert stored(session)["p1"].allowed_groups == ["legal", "research"]
    opensearch.set_paper_groups.assert_called_once_with("p1", ["legal", "research"])
    bumps.assert_called_once()
    # An indexing run already in flight could still write the old groups.
    assert PaperRepository(session).count_pending_index() == 1


def test_failed_index_update_is_reported_and_retried_by_the_next_run(session, bumps):
    paper = add_paper(session, "p1")
    PaperRepository(session).mark_indexed(paper.id, paper.version)
    session.commit()
    opensearch = MagicMock()
    opensearch.set_paper_groups.side_effect = ConnectionError("down")

    with pytest.raises(ConnectionError):
        access.set_paper_access(session, opensearch, SimpleNamespace(), "p1", [])

    assert stored(session)["p1"].allowed_groups == []
    assert PaperRepository(session).count_pending_index() == 1


def test_unknown_paper_is_an_error(session, bumps):
    with pytest.raises(PaperNotFound):
        access.set_paper_access(session, MagicMock(), SimpleNamespace(), "nope", ["public"])


def test_a_new_arxiv_revision_does_not_reset_access(session):
    add_paper(session, "2611.00001").allowed_groups = ["legal"]
    session.commit()

    revision = api_paper("2611.00001", title="Revised").model_dump(include=set(PaperCreate.model_fields))
    PaperRepository(session).upsert(PaperCreate(**revision))
    session.commit()

    paper = stored(session)["2611.00001"]
    assert (paper.title, paper.allowed_groups) == ("Revised", ["legal"])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@pytest.fixture
def api(auth):
    """Every endpoint that returns document content, over fake services."""
    services = SimpleNamespace(opensearch=make_fake_opensearch(), cache=make_fake_cache())
    app = make_app(
        opensearch=services.opensearch,
        embeddings=make_fake_embeddings(),
        ollama=make_fake_ollama(),
        langfuse_tracer=make_fake_langfuse(),
        cache=services.cache,
    )
    app.include_router(stream_router, prefix="/api/v1")
    app.include_router(hybrid_search.router, prefix="/api/v1")
    app.state.settings = SimpleNamespace(auth=auth)
    services.app = app
    return services


async def post(api, path, key=None):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with AsyncClient(transport=ASGITransport(app=api.app), base_url="http://test", headers=headers) as client:
        return await client.post(f"/api/v1/{path}", json={"query": "q"})


@pytest.mark.parametrize("path", ["ask", "stream", "hybrid-search/"])
@pytest.mark.parametrize("key, groups", [("alice-key", ["public", "research"]), (None, ["public"])])
async def test_every_endpoint_searches_with_the_callers_groups(api, path, key, groups):
    await post(api, path, key)

    assert api.opensearch.search_unified.call_args.kwargs["groups"] == groups


@pytest.mark.parametrize("path", ["ask", "stream", "hybrid-search/"])
async def test_every_endpoint_rejects_a_bad_key_before_searching(api, path):
    response = await post(api, path, "wrong")

    assert response.status_code == 401
    api.opensearch.search_unified.assert_not_called()


async def test_answers_are_cached_and_looked_up_under_the_callers_groups(api):
    await post(api, "ask", "alice-key")

    assert api.cache.find_cached_response.call_args.args[1] == ["public", "research"]
    assert api.cache.store_response.call_args.args[2] == ["public", "research"]


@pytest.mark.parametrize("path", ["ask", "stream"])
async def test_answer_written_while_a_paper_is_restricted_is_not_served_from_cache(api, path):
    redis = fake_redis()
    cache = CacheClient(redis, SETTINGS)
    cache.append_to_session_history = AsyncMock()  # the fake Redis has no transactions
    ollama = make_fake_ollama()
    api.app.dependency_overrides[get_cache_client] = lambda: cache
    api.app.dependency_overrides[get_ollama_client] = lambda: ollama
    restrict = [True]

    def restrict_once():
        if restrict:
            restrict.pop()
            redis.store[CORPUS_GENERATION_KEY] = "1"  # as set_paper_access does

    async def generate(**kwargs):
        restrict_once()
        return {"response": "From the paper."}

    async def generate_stream(**kwargs):
        restrict_once()
        yield {"response": "From the paper.", "done": True}

    ollama.generate = generate
    ollama.generate_stream = generate_stream
    search = api.opensearch.search_unified

    await post(api, path)
    await post(api, path)
    assert search.call_count == 2  # the first answer may quote the paper, so it is not reused

    await post(api, path)
    assert search.call_count == 2  # the second was written after the change, so it is
