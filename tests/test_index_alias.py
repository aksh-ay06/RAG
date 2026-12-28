"""Zero-downtime index lifecycle: the chunk index is served through an alias.

Uses an in-memory model of OpenSearch's index and alias APIs (update_aliases
applies all actions atomically, as OpenSearch does).
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from opensearchpy.exceptions import NotFoundError, RequestError
from src.repositories.paper import PaperRepository
from src.services.opensearch.client import OpenSearchClient

from tests.factories import sqlite_session, stored
from tests.test_index_watermark import add_paper, edit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "airflow" / "dags"))
from arxiv_ingestion.reindex import rebuild_into_new_index  # noqa: E402

ALIAS = "arxiv-papers-chunks"


class FakeIndices:
    def __init__(self):
        self.docs: dict[str, dict] = {}  # physical index -> {doc_id: doc}
        self.aliases: dict[str, set] = {}  # alias -> physical indices
        self.update_calls = []

    def resolve(self, name):
        if name in self.aliases:
            (index,) = self.aliases[name]
            return index
        return name

    def exists(self, index):
        return index in self.docs or index in self.aliases

    def create(self, index, body):
        if self.exists(index):
            raise RequestError(400, "resource_already_exists_exception", {})
        self.docs[index] = {}

    def get_alias(self, name):
        if name not in self.aliases:
            raise NotFoundError(404, "alias_missing", {})
        return {index: {"aliases": {name: {}}} for index in self.aliases[name]}

    def update_aliases(self, body):
        self.update_calls.append(body["actions"])
        aliases = {alias: set(indices) for alias, indices in self.aliases.items()}
        docs = dict(self.docs)
        for action in body["actions"]:
            (kind, args), = action.items()
            if kind == "add":
                assert args["index"] in docs, f"no such index {args['index']}"
                assert args["alias"] not in docs, "alias name collides with an index"
                aliases.setdefault(args["alias"], set()).add(args["index"])
            elif kind == "remove":
                aliases[args["alias"]].discard(args["index"])
            elif kind == "remove_index":
                docs.pop(args["index"])
        self.aliases = {alias: indices for alias, indices in aliases.items() if indices}
        self.docs = docs

    def delete(self, index):
        self.docs.pop(index)

    def refresh(self, index):
        pass

    def stats(self, index):
        targets = self.aliases.get(index, {index})
        return {"indices": {t: {"total": {"docs": {"count": len(self.docs[t]), "deleted": 0}, "store": {"size_in_bytes": 10}}} for t in targets}}


def make_client() -> OpenSearchClient:
    settings = SimpleNamespace(
        opensearch=SimpleNamespace(
            index_name="arxiv-papers", chunk_index_suffix="chunks", use_ssl=False, timeout_seconds=1,
            vector_dimension=4, vector_space_type="cosinesimil",
        )
    )
    client = OpenSearchClient(host="http://opensearch.invalid:9200", settings=settings)
    fake = FakeIndices()

    def update_by_query(index, body, refresh):
        docs = fake.docs[fake.resolve(index)]
        matching = [key for key, doc in docs.items() if doc["arxiv_id"] == body["query"]["term"]["arxiv_id"]]
        for key in matching:
            docs[key] = {**docs[key], "allowed_groups": body["script"]["params"]["groups"]}
        return {"updated": len(matching)}

    client.client = SimpleNamespace(indices=fake, update_by_query=update_by_query)
    return client


def indices(client) -> FakeIndices:
    return client.client.indices


# ---------------------------------------------------------------------------
# Alias lifecycle
# ---------------------------------------------------------------------------


def test_first_setup_creates_index_behind_alias():
    client = make_client()

    assert client._create_hybrid_index() is True
    assert client._create_hybrid_index() is False

    assert client.physical_indices() == [f"{ALIAS}-v1"]


def test_concurrent_first_setup_attaches_alias_to_the_same_index():
    """Another worker created the index but has not added the alias yet."""
    client = make_client()
    indices(client).docs[f"{ALIAS}-v1"] = {}

    client._create_hybrid_index()

    assert client.physical_indices() == [f"{ALIAS}-v1"]


def test_swap_is_one_atomic_update_and_old_index_is_deleted():
    client = make_client()
    client._create_hybrid_index()
    new = client.create_physical_index()

    client.point_alias_at(new)

    assert client.physical_indices() == [new]
    assert f"{ALIAS}-v1" not in indices(client).docs
    assert len(indices(client).update_calls[-1]) == 2  # remove old + add new, together


def test_legacy_concrete_index_is_replaced_by_alias_atomically():
    """Deployments from before aliases have a concrete index named like the alias."""
    client = make_client()
    indices(client).docs[ALIAS] = {"old": {}}
    new = client.create_physical_index()

    client.point_alias_at(new)

    assert client.physical_indices() == [new]
    assert ALIAS not in indices(client).docs
    assert indices(client).update_calls[-1][0] == {"remove_index": {"index": ALIAS}}


def test_refuses_to_delete_the_serving_index():
    client = make_client()
    client._create_hybrid_index()

    with pytest.raises(ValueError):
        client.delete_physical_index(f"{ALIAS}-v1")


def test_stats_sum_over_physical_indices():
    client = make_client()
    client._create_hybrid_index()
    indices(client).docs[f"{ALIAS}-v1"] = {"a": {}, "b": {}}

    stats = client.get_index_stats()

    assert stats["document_count"] == 2
    assert stats["physical_indices"] == [f"{ALIAS}-v1"]


# ---------------------------------------------------------------------------
# Rebuild into a new index
# ---------------------------------------------------------------------------


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


class RecordingIndexer:
    """Indexing service that writes one doc per paper into its client's index and
    records which physical index was serving searches at that moment."""

    def __init__(self, target: OpenSearchClient, serving_client: OpenSearchClient, failing=(), on_index=None):
        self.target = target
        self.serving_client = serving_client
        self.failing = set(failing)
        self.on_index = on_index
        self.embeddings_client = SimpleNamespace(close=AsyncMock())
        self.serving_during_rebuild = set()

    async def index_papers(self, docs):
        return {doc["arxiv_id"]: await self.index_paper(doc) for doc in docs}

    async def index_paper(self, doc):
        self.serving_during_rebuild.update(self.serving_client.physical_indices())
        if self.on_index:
            self.on_index(doc)
        if doc["arxiv_id"] in self.failing:
            return {"errors": 1}
        indices(self.target).docs[self.target.index_name][doc["arxiv_id"]] = doc
        return {"errors": 0}


async def test_rebuild_serves_old_index_until_atomic_swap(session):
    client = make_client()
    client._create_hybrid_index()
    for i in range(5):
        add_paper(session, f"p{i}")
    indexers = []

    def make(target):
        indexers.append(RecordingIndexer(target, client))
        return indexers[-1]

    result = await rebuild_into_new_index(session, client, make, batch_size=2)

    assert {s for i in indexers for s in i.serving_during_rebuild} == {f"{ALIAS}-v1"}  # old index served throughout
    assert client.physical_indices() == [result["new_index"]]
    assert len(indices(client).docs[result["new_index"]]) == 5
    assert f"{ALIAS}-v1" not in indices(client).docs
    assert PaperRepository(session).count_pending_index() == 0


async def test_paper_changed_during_rebuild_is_pending_afterwards(session):
    client = make_client()
    client._create_hybrid_index()
    for arxiv_id in ("a", "b"):
        add_paper(session, arxiv_id)

    def edit_a_once_written(doc):
        if doc["arxiv_id"] == "a":
            edit(session, stored(session)["a"])  # a new version lands mid-rebuild

    await rebuild_into_new_index(session, client, lambda target: RecordingIndexer(target, client, on_index=edit_a_once_written))

    assert {p.arxiv_id for p in PaperRepository(session).get_papers_pending_index()} == {"a"}


async def test_too_many_failures_keep_the_old_index(session):
    client = make_client()
    client._create_hybrid_index()
    for i in range(4):
        add_paper(session, f"p{i}")

    with pytest.raises(RuntimeError, match="keeping the current index"):
        await rebuild_into_new_index(session, client, lambda target: RecordingIndexer(target, client, failing={"p0"}))

    assert client.physical_indices() == [f"{ALIAS}-v1"]
    assert list(indices(client).docs) == [f"{ALIAS}-v1"]  # the half-built index was deleted


async def test_failures_within_tolerance_swap_and_leave_failed_papers_pending(session):
    client = make_client()
    client._create_hybrid_index()
    for i in range(4):
        add_paper(session, f"p{i}")

    result = await rebuild_into_new_index(
        session, client, lambda target: RecordingIndexer(target, client, failing={"p0"}), max_failure_ratio=0.5
    )

    assert client.physical_indices() == [result["new_index"]]
    assert {p.arxiv_id for p in PaperRepository(session).get_papers_pending_index()} == {"p0"}


async def test_paper_restricted_during_rebuild_is_restricted_when_the_new_index_goes_live(session):
    client = make_client()
    client._create_hybrid_index()
    for arxiv_id in ("a", "b"):
        add_paper(session, arxiv_id)
    groups_at_swap = {}
    swap = client.point_alias_at

    def record_then_swap(new_index):
        groups_at_swap.update({key: doc["allowed_groups"] for key, doc in indices(client).docs[new_index].items()})
        swap(new_index)

    client.point_alias_at = record_then_swap

    def restrict_a_once_written(doc):
        if doc["arxiv_id"] == "b":
            stored(session)["a"].allowed_groups = ["legal"]
            session.commit()

    await rebuild_into_new_index(session, client, lambda target: RecordingIndexer(target, client, on_index=restrict_a_once_written))

    assert groups_at_swap == {"a": ["legal"], "b": ["public"]}


async def test_failed_access_correction_keeps_the_old_index(session):
    """Going live anyway would make the restricted paper readable again."""
    client = make_client()
    client._create_hybrid_index()
    add_paper(session, "a")
    client.client.update_by_query = lambda **kwargs: {"failures": ["conflict"]}

    def restrict(doc):
        stored(session)["a"].allowed_groups = ["legal"]
        session.commit()

    with pytest.raises(RuntimeError, match="only partly applied"):
        await rebuild_into_new_index(session, client, lambda target: RecordingIndexer(target, client, on_index=restrict))

    assert list(indices(client).docs) == [f"{ALIAS}-v1"]
