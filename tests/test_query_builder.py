"""QueryBuilder: the OpenSearch query bodies it produces."""

from src.services.opensearch.query_builder import QueryBuilder


def test_text_query_matches_exact_words_over_chunk_fields():
    body = QueryBuilder(query="attention", search_chunks=True).build()

    match = body["query"]["bool"]["must"][0]["multi_match"]
    assert match["query"] == "attention"
    assert match["fields"] == ["chunk_text^3", "title^2", "abstract^1"]
    assert "fuzziness" not in match  # slower and less accurate; see evals/


def test_paper_mode_searches_title_abstract_authors():
    body = QueryBuilder(query="attention", search_chunks=False).build()

    assert body["query"]["bool"]["must"][0]["multi_match"]["fields"] == ["title^3", "abstract^2", "authors^1"]


def test_chunk_mode_never_returns_embeddings():
    body = QueryBuilder(query="attention", search_chunks=True).build()

    assert body["_source"] == {"excludes": ["embedding"]}


def test_categories_become_a_filter_not_a_scoring_clause():
    body = QueryBuilder(query="attention", categories=["cs.AI", "cs.LG"]).build()

    assert body["query"]["bool"]["filter"] == [{"terms": {"categories": ["cs.AI", "cs.LG"]}}]


def test_no_filter_without_categories():
    assert "filter" not in QueryBuilder(query="attention").build()["query"]["bool"]


def test_relevance_order_for_text_queries():
    assert "sort" not in QueryBuilder(query="attention").build()


def test_latest_papers_sorts_by_date_then_score():
    body = QueryBuilder(query="attention", latest_papers=True).build()

    assert body["sort"] == [{"published_date": {"order": "desc"}}, "_score"]


def test_blank_query_matches_everything_newest_first():
    body = QueryBuilder(query="   ").build()

    assert body["query"]["bool"]["must"] == [{"match_all": {}}]
    assert body["sort"][0] == {"published_date": {"order": "desc"}}


def test_pagination_fields():
    body = QueryBuilder(query="attention", size=25, from_=50).build()

    assert (body["size"], body["from"], body["track_total_hits"]) == (25, 50, True)
