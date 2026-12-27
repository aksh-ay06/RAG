"""Hybrid search must honour from_ (pagination) and report a cross-page total."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from src.services.opensearch.client import OpenSearchClient

DEPTH = 50
EMBEDDING = [0.1] * 4


def make_client(total_hits: int = 120, page_hits: int = 10) -> OpenSearchClient:
    settings = SimpleNamespace(
        opensearch=SimpleNamespace(
            index_name="arxiv-papers",
            chunk_index_suffix="chunks",
            use_ssl=False,
            timeout_seconds=1,
            hybrid_pagination_depth=DEPTH,
        )
    )
    client = OpenSearchClient(host="http://opensearch.invalid:9200", settings=settings)
    client.client = MagicMock()
    client.client.search.return_value = {
        "hits": {
            "total": {"value": total_hits},
            "hits": [
                {"_id": f"c{i}", "_score": 0.5, "_source": {"arxiv_id": f"p{i}", "chunk_text": "t"}}
                for i in range(page_hits)
            ],
        }
    }
    return client


def sent_body(client: OpenSearchClient) -> dict:
    return client.client.search.call_args.kwargs["body"]


def test_hybrid_search_forwards_offset():
    client = make_client()

    client.search_unified(query="q", query_embedding=EMBEDDING, size=10, from_=20, use_hybrid=True)

    body = sent_body(client)
    assert body["from"] == 20
    assert body["size"] == 10


def test_pagination_depth_is_constant_across_pages():
    """OpenSearch requires the same pagination_depth for every page of a query."""
    client = make_client()
    depths, knn_ks = [], []

    for offset in (0, 10, 30):
        client.search_unified(query="q", query_embedding=EMBEDDING, size=10, from_=offset, use_hybrid=True)
        hybrid = sent_body(client)["query"]["hybrid"]
        depths.append(hybrid["pagination_depth"])
        knn_ks.append(hybrid["queries"][1]["knn"]["embedding"]["k"])

    assert depths == [DEPTH, DEPTH, DEPTH]
    assert knn_ks == [DEPTH, DEPTH, DEPTH]


def test_hybrid_total_reports_all_matches_not_page_size():
    client = make_client(total_hits=30, page_hits=10)

    results = client.search_unified(query="q", query_embedding=EMBEDDING, size=10, from_=0, use_hybrid=True)

    assert len(results["hits"]) == 10
    assert results["total"] == 30


def test_hybrid_total_is_capped_at_reachable_depth():
    client = make_client(total_hits=500)

    results = client.search_unified(query="q", query_embedding=EMBEDDING, size=10, from_=0, use_hybrid=True)

    assert results["total"] == DEPTH


def test_offset_beyond_depth_returns_empty_without_querying():
    client = make_client()

    results = client.search_unified(query="q", query_embedding=EMBEDDING, size=10, from_=DEPTH, use_hybrid=True)

    assert results == {"total": 0, "hits": []}
    client.client.search.assert_not_called()


# ---------------------------------------------------------------------------
# min_score
# ---------------------------------------------------------------------------


def client_with_scores(scores) -> OpenSearchClient:
    client = make_client()
    client.client.search.return_value = {
        "hits": {
            "total": {"value": len(scores)},
            "hits": [{"_id": f"c{i}", "_score": s, "_source": {"arxiv_id": f"p{i}"}} for i, s in enumerate(scores)],
        }
    }
    return client


def test_hybrid_min_score_total_counts_only_passing_results():
    """Regression: total was the unfiltered count, an upper bound, when min_score was set."""
    client = client_with_scores([0.9, 0.8, 0.7, 0.2, 0.1])

    results = client.search_unified(query="q", query_embedding=EMBEDDING, size=2, from_=0, use_hybrid=True, min_score=0.5)

    assert results["total"] == 3
    assert [h["chunk_id"] for h in results["hits"]] == ["c0", "c1"]


def test_hybrid_min_score_pages_over_passing_results():
    client = client_with_scores([0.9, 0.8, 0.7, 0.2, 0.1])

    page_two = client.search_unified(query="q", query_embedding=EMBEDDING, size=2, from_=2, use_hybrid=True, min_score=0.5)

    assert [h["chunk_id"] for h in page_two["hits"]] == ["c2"]  # page boundaries are over passing hits only
    body = sent_body(client)
    assert (body["from"], body["size"]) == (0, DEPTH)  # all reachable results fetched once


def test_bm25_applies_min_score_server_side():
    """Regression: BM25 search silently ignored min_score."""
    client = make_client()

    client.search_unified(query="q", use_hybrid=False, min_score=1.5)

    assert sent_body(client)["min_score"] == 1.5


def test_bm25_without_min_score_sends_none():
    client = make_client()

    client.search_unified(query="q", use_hybrid=False)

    assert "min_score" not in sent_body(client)


def test_keyword_search_ranks_by_relevance_unless_asked_for_the_latest():
    client = make_client()

    client.search_papers("q")
    assert "sort" not in sent_body(client)

    client.search_papers("q", latest=True)
    assert "published_date" in sent_body(client)["sort"][0]
