import asyncio
import logging

from src.config import get_settings
from src.db.factory import make_database
from src.repositories.paper import PaperRepository
from src.services.cache.factory import bump_corpus_generation
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.opensearch.factory import make_opensearch_client_fresh

logger = logging.getLogger(__name__)

# Upper bound on papers indexed per run. Anything left over stays pending and is
# picked up by the next run, so a large backlog (e.g. the first run after
# deploying the watermark) drains over several runs instead of one huge task.
MAX_PAPERS_PER_RUN = 200


def _paper_to_index_doc(paper) -> dict:
    return {
        "id": str(paper.id),
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "authors": paper.authors,
        "abstract": paper.abstract,
        "categories": paper.categories,
        "published_date": paper.published_date,
        "raw_text": paper.raw_text,
        "sections": paper.sections,
    }


def _empty_stats() -> dict:
    return {
        "papers_processed": 0,
        "papers_marked_indexed": 0,
        "total_chunks_created": 0,
        "total_chunks_indexed": 0,
        "total_embeddings_generated": 0,
        "total_stale_chunks_deleted": 0,
        "total_errors": 0,
        "failed_arxiv_ids": [],
    }


async def index_pending_papers(session, indexing_service, limit: int = MAX_PAPERS_PER_RUN) -> dict:
    """Index every paper whose current version is not yet in OpenSearch.

    Each paper is marked indexed (and committed) only after its chunks are fully
    written, so a crash or failure part-way through loses no progress and leaves
    failed papers pending for the next run. Indexing is idempotent, so re-processing
    a paper that was written but not yet marked is harmless.
    """
    repo = PaperRepository(session)
    papers = repo.get_papers_pending_index(limit=limit)
    stats = _empty_stats()

    if not papers:
        logger.info("No papers pending indexing")
        return stats

    logger.info(f"Indexing {len(papers)} pending papers for hybrid search")

    try:
        for paper in papers:
            indexed_version = paper.version  # the version we are about to index
            result = await indexing_service.index_paper(_paper_to_index_doc(paper))

            stats["papers_processed"] += 1
            stats["total_chunks_created"] += result["chunks_created"]
            stats["total_chunks_indexed"] += result["chunks_indexed"]
            stats["total_embeddings_generated"] += result["embeddings_generated"]
            stats["total_stale_chunks_deleted"] += result["stale_chunks_deleted"]
            stats["total_errors"] += result["errors"]

            if result["errors"]:
                stats["failed_arxiv_ids"].append(paper.arxiv_id)
                continue

            if repo.mark_indexed(paper.id, indexed_version):
                stats["papers_marked_indexed"] += 1
            else:
                logger.info(f"Paper {paper.arxiv_id} changed while indexing; it stays pending for the next run")
            session.commit()
    finally:
        indexing_service.refresh_index()
        await indexing_service.embeddings_client.close()

    return stats


def index_papers_hybrid(**context):
    """Index papers with chunking and vector embeddings for hybrid search.

    Postgres is the source of truth; the OpenSearch index is derived from it. This
    task indexes every paper whose current version is not yet in the index (see
    ``Paper.indexed_version``), independent of which papers the fetch task
    touched, so papers that failed in earlier runs are retried automatically.

    Steps per paper: chunk (600 words, 100 overlap), embed with Jina AI, write
    chunks to OpenSearch under deterministic IDs, remove stale chunks, mark indexed.
    """
    database = make_database()
    try:
        with database.get_session() as session:
            stats = asyncio.run(index_pending_papers(session, make_hybrid_indexing_service()))
    finally:
        database.teardown()

    logger.info(
        f"Hybrid indexing complete: {stats['papers_processed']} papers processed, "
        f"{stats['papers_marked_indexed']} marked indexed, "
        f"{stats['total_chunks_indexed']} chunks indexed, "
        f"{len(stats['failed_arxiv_ids'])} failed"
    )

    if stats["papers_marked_indexed"]:
        # The searchable corpus changed: stop serving cached answers built from the
        # previous version of it.
        bump_corpus_generation(get_settings())

    ti = context.get("ti")
    if ti:
        ti.xcom_push(key="hybrid_index_stats", value=stats)

    # Individual failures stay pending and are retried next run. If nothing at all
    # succeeded, the cause is likely systemic (embeddings API or OpenSearch down),
    # so fail the task loudly instead of reporting success.
    if stats["papers_processed"] and len(stats["failed_arxiv_ids"]) == stats["papers_processed"]:
        raise RuntimeError(
            f"All {stats['papers_processed']} papers failed to index: {stats['failed_arxiv_ids'][:10]}"
        )

    if stats["failed_arxiv_ids"]:
        logger.warning(f"Papers left pending after indexing failures: {stats['failed_arxiv_ids']}")

    return stats


def verify_hybrid_index(**context):
    """Verify hybrid index health and get statistics."""
    try:
        opensearch_client = make_opensearch_client_fresh()

        stats = opensearch_client.client.indices.stats(index=opensearch_client.index_name)

        count = opensearch_client.client.count(index=opensearch_client.index_name)

        paper_count_query = {"aggs": {"unique_papers": {"cardinality": {"field": "arxiv_id"}}}, "size": 0}

        paper_count_response = opensearch_client.client.search(index=opensearch_client.index_name, body=paper_count_query)

        unique_papers = paper_count_response["aggregations"]["unique_papers"]["value"]

        result = {
            "index_name": opensearch_client.index_name,
            "total_chunks": count["count"],
            "unique_papers": unique_papers,
            "avg_chunks_per_paper": (count["count"] / unique_papers if unique_papers > 0 else 0),
            "index_size_mb": stats["indices"][opensearch_client.index_name]["total"]["store"]["size_in_bytes"] / (1024 * 1024),
        }

        logger.info(
            f"Hybrid index stats: {result['total_chunks']} chunks, "
            f"{result['unique_papers']} papers, "
            f"{result['avg_chunks_per_paper']:.1f} chunks/paper"
        )

        return result

    except Exception as e:
        logger.exception(f"Failed to verify hybrid index: {e}")
        raise