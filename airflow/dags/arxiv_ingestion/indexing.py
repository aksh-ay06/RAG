import asyncio
import logging
from typing import Callable, Optional

from src.config import get_settings
from src.db.factory import make_database
from src.repositories.paper import PaperRepository
from src.services.access import access_lock, apply_current_groups
from src.services.cache.factory import bump_corpus_generation
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.opensearch.factory import make_opensearch_client_fresh

logger = logging.getLogger(__name__)

# Papers loaded from PostgreSQL at a time (full texts are large). Runs repeat this until
# nothing is pending or INDEXING__MAX_PAPERS_PER_RUN is reached.
LOAD_BATCH_SIZE = 200


def _paper_to_index_doc(paper) -> dict:
    return {
        "id": str(paper.id),
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "authors": paper.authors,
        "abstract": paper.abstract,
        "categories": paper.categories,
        "allowed_groups": paper.allowed_groups,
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
        "access_corrected": 0,
        "failed_arxiv_ids": [],
    }


async def index_pending_papers(session, indexing_service, limit: int = LOAD_BATCH_SIZE, papers_per_batch: int = 50) -> dict:
    """Index every paper whose current version is not yet in OpenSearch.

    Papers are marked indexed (and committed, per batch) only after their chunks are
    fully written, so a crash or failure part-way through loses no progress and leaves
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
        for start in range(0, len(papers), papers_per_batch):
            batch = papers[start : start + papers_per_batch]
            versions = {paper.id: paper.version for paper in batch}  # the versions we are about to index
            written_groups = {paper.id: paper.allowed_groups for paper in batch}
            results = await indexing_service.index_papers([_paper_to_index_doc(paper) for paper in batch])
            with access_lock(session):  # before mark_indexed, which leaves uncommitted changes
                stats["access_corrected"] += apply_current_groups(session, indexing_service.opensearch_client, written_groups)

            for paper in batch:
                result = results[paper.arxiv_id]
                stats["papers_processed"] += 1
                stats["total_chunks_created"] += result["chunks_created"]
                stats["total_chunks_indexed"] += result["chunks_indexed"]
                stats["total_embeddings_generated"] += result["embeddings_generated"]
                stats["total_stale_chunks_deleted"] += result["stale_chunks_deleted"]
                stats["total_errors"] += result["errors"]

                if result["errors"]:
                    stats["failed_arxiv_ids"].append(paper.arxiv_id)
                elif repo.mark_indexed(paper.id, versions[paper.id]):
                    stats["papers_marked_indexed"] += 1
                else:
                    logger.info(f"Paper {paper.arxiv_id} changed while indexing; it stays pending for the next run")
            session.commit()
    finally:
        indexing_service.refresh_index()
        await indexing_service.embeddings_client.close()

    return stats


async def drain_pending(
    session, make_indexing_service: Callable, batch_size: int = LOAD_BATCH_SIZE, max_papers: Optional[int] = None
) -> dict:
    """Index pending papers batch by batch until none are left, ``max_papers`` have been
    processed, or a batch makes no progress.

    Papers that keep failing stay pending (the next scheduled run retries them);
    stopping on a batch that marks nothing keeps them from looping forever.
    """
    totals = {"batches": 0, **_empty_stats()}
    papers_per_batch = get_settings().indexing.papers_per_batch
    while max_papers is None or totals["papers_processed"] < max_papers:
        limit = batch_size if max_papers is None else min(batch_size, max_papers - totals["papers_processed"])
        stats = await index_pending_papers(session, make_indexing_service(), limit=limit, papers_per_batch=papers_per_batch)
        totals["batches"] += 1
        for key, value in stats.items():
            totals[key] += value
        session.expunge_all()  # do not keep every full text of the run in memory
        if stats["papers_processed"] == 0 or stats["papers_marked_indexed"] == 0:
            break
        logger.info(f"Indexing progress: {totals['papers_marked_indexed']} papers so far")
    totals["failed_arxiv_ids"] = list(dict.fromkeys(totals["failed_arxiv_ids"]))
    return totals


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
            stats = asyncio.run(
                drain_pending(session, make_hybrid_indexing_service, max_papers=get_settings().indexing.max_papers_per_run)
            )
    finally:
        database.teardown()

    logger.info(
        f"Hybrid indexing complete: {stats['papers_processed']} papers processed, "
        f"{stats['papers_marked_indexed']} marked indexed, "
        f"{stats['total_chunks_indexed']} chunks indexed, "
        f"{len(stats['failed_arxiv_ids'])} failed"
    )

    if stats["papers_marked_indexed"] or stats["access_corrected"]:
        # The searchable corpus changed: stop serving cached answers built from the
        # previous version of it.
        bump_corpus_generation(get_settings())

    ti = context.get("ti")
    if ti:
        ti.xcom_push(key="hybrid_index_stats", value=stats)

    # Individual failures stay pending and are retried next run. If nothing at all
    # succeeded, the cause is likely systemic (embeddings API or OpenSearch down),
    # so fail the task loudly instead of reporting success.
    if stats["failed_arxiv_ids"] and not stats["papers_marked_indexed"]:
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

        stats = opensearch_client.get_index_stats()

        count = opensearch_client.client.count(index=opensearch_client.index_name)

        paper_count_query = {"aggs": {"unique_papers": {"cardinality": {"field": "arxiv_id"}}}, "size": 0}

        paper_count_response = opensearch_client.client.search(index=opensearch_client.index_name, body=paper_count_query)

        unique_papers = paper_count_response["aggregations"]["unique_papers"]["value"]

        result = {
            "index_name": opensearch_client.index_name,
            "total_chunks": count["count"],
            "unique_papers": unique_papers,
            "avg_chunks_per_paper": (count["count"] / unique_papers if unique_papers > 0 else 0),
            "index_size_mb": stats.get("size_in_bytes", 0) / (1024 * 1024),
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