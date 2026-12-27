"""Indexing must be idempotent and never remove a paper from search on failure.

Uses the real HybridIndexingService, TextChunker and OpenSearchClient, with an
in-memory store standing in for the OpenSearch cluster.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import opensearchpy.helpers
import pytest
from src.services.indexing.hybrid_indexer import HybridIndexingService
from src.services.indexing.text_chunker import TextChunker
from src.services.opensearch.client import OpenSearchClient


class InMemoryCluster:
    """Just enough of OpenSearch for indexing: bulk writes by _id, delete_by_query, refresh."""

    def __init__(self):
        self.docs: dict[str, dict] = {}
        self.fail_ids: set[str] = set()
        self.indices = SimpleNamespace(refresh=lambda index: None)

    def bulk(self, client, actions, refresh=False, raise_on_error=True):
        ok, errors = 0, []
        for action in actions:
            if action["_id"] in self.fail_ids:
                errors.append({"index": {"_id": action["_id"], "error": "simulated"}})
                continue
            self.docs[action["_id"]] = action["_source"]
            ok += 1
        return ok, errors

    def delete_by_query(self, index, body, refresh=False, conflicts=None):
        query = body["query"]["bool"]
        should = query["filter"][0]["bool"]["should"]
        exact = next(c["terms"]["arxiv_id"] for c in should if "terms" in c)
        prefixes = tuple(c["prefix"]["arxiv_id"] for c in should if "prefix" in c)
        keep = set(query["must_not"][0]["ids"]["values"]) if "must_not" in query else set()

        def same_paper(doc):
            return doc["arxiv_id"] in exact or doc["arxiv_id"].startswith(prefixes)

        doomed = [i for i, d in self.docs.items() if same_paper(d) and i not in keep]
        for doc_id in doomed:
            del self.docs[doc_id]
        return {"deleted": len(doomed)}

    def ids_for(self, arxiv_id: str) -> set[str]:
        return {i for i, d in self.docs.items() if d["arxiv_id"] == arxiv_id}


@pytest.fixture
def cluster(monkeypatch):
    cluster = InMemoryCluster()
    monkeypatch.setattr(opensearchpy.helpers, "bulk", cluster.bulk)
    return cluster


def make_service(cluster) -> HybridIndexingService:
    settings = SimpleNamespace(
        opensearch=SimpleNamespace(index_name="arxiv-papers", chunk_index_suffix="chunks", use_ssl=False, timeout_seconds=1)
    )
    opensearch = OpenSearchClient(host="http://opensearch.invalid:9200", settings=settings)
    opensearch.client = cluster

    embeddings = AsyncMock()
    embeddings.model = "test-embedding-model"
    embeddings.embed_passages.side_effect = lambda texts, batch_size: [[0.1] * 4 for _ in texts]

    chunker = TextChunker(chunk_size=50, overlap_size=10, min_chunk_size=10)
    return HybridIndexingService(chunker=chunker, embeddings_client=embeddings, opensearch_client=opensearch)


def paper(arxiv_id: str = "2401.00001", words: int = 200) -> dict:
    return {
        "id": "00000000-0000-0000-0000-000000000001",
        "arxiv_id": arxiv_id,
        "title": "T",
        "abstract": "A",
        "raw_text": " ".join(f"w{i}" for i in range(words)),
        "authors": ["Ada"],
        "categories": ["cs.AI"],
    }


async def test_reindexing_does_not_duplicate_chunks(cluster):
    service = make_service(cluster)

    first = await service.index_paper(paper())
    ids_after_first = cluster.ids_for("2401.00001")
    second = await service.index_paper(paper())

    assert first["errors"] == second["errors"] == 0
    assert cluster.ids_for("2401.00001") == ids_after_first
    assert len(cluster.docs) == first["chunks_created"]


async def test_chunk_ids_are_deterministic(cluster):
    service = make_service(cluster)

    stats = await service.index_paper(paper())

    expected = {f"2401.00001:{i}" for i in range(stats["chunks_created"])}
    assert cluster.ids_for("2401.00001") == expected


async def test_shorter_new_version_removes_stale_chunks(cluster):
    service = make_service(cluster)

    long_stats = await service.index_paper(paper(words=400))
    short_stats = await service.index_paper(paper(words=60))

    assert long_stats["chunks_created"] > short_stats["chunks_created"]
    assert len(cluster.ids_for("2401.00001")) == short_stats["chunks_created"]
    assert short_stats["stale_chunks_deleted"] == long_stats["chunks_created"] - short_stats["chunks_created"]


async def test_legacy_auto_id_chunks_are_cleaned_up_and_other_papers_untouched(cluster):
    cluster.docs["auto-generated-legacy-id"] = {"arxiv_id": "2401.00001", "chunk_index": 0}
    cluster.docs["other-paper-chunk"] = {"arxiv_id": "2401.99999", "chunk_index": 0}
    service = make_service(cluster)

    await service.index_paper(paper())

    assert "auto-generated-legacy-id" not in cluster.docs
    assert "other-paper-chunk" in cluster.docs


async def test_chunks_under_legacy_versioned_id_are_replaced(cluster):
    """Chunks indexed before IDs were normalized ("2401.00001v1") must not linger
    as duplicates once the paper is re-indexed as "2401.00001"."""
    cluster.docs["2401.00001v1:0"] = {"arxiv_id": "2401.00001v1", "chunk_index": 0}
    cluster.docs["2401.000011:0"] = {"arxiv_id": "2401.000011", "chunk_index": 0}  # different paper
    service = make_service(cluster)

    await service.index_paper(paper())

    assert "2401.00001v1:0" not in cluster.docs
    assert "2401.000011:0" in cluster.docs


async def test_embedding_failure_keeps_previous_version_searchable(cluster):
    service = make_service(cluster)
    await service.index_paper(paper())
    before = dict(cluster.docs)

    service.embeddings_client.embed_passages.side_effect = RuntimeError("Jina is down")
    stats = await service.index_paper(paper(words=60))

    assert stats["errors"] == 1
    assert cluster.docs == before


async def test_partial_write_does_not_delete_stale_chunks(cluster):
    service = make_service(cluster)
    old = await service.index_paper(paper(words=400))
    cluster.fail_ids = {"2401.00001:0"}

    stats = await service.index_paper(paper(words=60))

    assert stats["errors"] == 1
    # Old chunks beyond the new length are still present: nothing was deleted.
    assert len(cluster.ids_for("2401.00001")) == old["chunks_created"]


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


async def test_batch_indexes_like_single_papers_with_one_embedding_call(cluster):
    single, batch = make_service(cluster), make_service(cluster)
    papers = [paper(f"2401.0000{i}") for i in range(3)]
    for p in papers:
        await single.index_paper(p)
    expected = dict(cluster.docs)
    cluster.docs.clear()

    stats = await batch.index_papers(papers)

    assert cluster.docs == expected
    assert batch.embeddings_client.embed_passages.await_count == 1
    assert {i: s["errors"] for i, s in stats.items()} == {p["arxiv_id"]: 0 for p in papers}


async def test_one_bad_paper_does_not_hold_back_its_batch(cluster):
    service = make_service(cluster)
    cluster.fail_ids = {"2401.00001:0"}

    stats = await service.index_papers([paper("2401.00001"), paper("2401.00002")])

    assert stats["2401.00001"]["errors"] == 1
    assert stats["2401.00002"]["errors"] == 0


async def test_paper_is_searchable_by_abstract_until_its_pdf_is_parsed(cluster):
    """Regression: a paper without PDF text produced no chunks but was marked indexed,
    so with 50 PDFs per run most of a large corpus could not be found."""
    service = make_service(cluster)

    await service.index_papers([{**paper(), "raw_text": None}])
    assert [d["chunk_text"] for d in cluster.docs.values()] == ["T\n\nAbstract: A"]

    await service.index_papers([paper()])
    assert "w0" in cluster.docs["2401.00001:0"]["chunk_text"]
