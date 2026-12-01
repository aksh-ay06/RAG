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
