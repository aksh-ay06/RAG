"""Rebuild the OpenSearch index from PostgreSQL, the source of truth (#8).

Used after a mapping change, an embedding-model change, or to repair a damaged
index. Indexing is idempotent (deterministic chunk IDs, stale chunks removed),
so a rebuild over a live index replaces documents in place and search keeps
working throughout. ``recreate_index`` drops the index first, which is only
needed for mapping changes and makes search unavailable until the rebuild ends.
"""

import asyncio
import logging
from typing import Callable

from src.config import get_settings
from src.db.factory import make_database
from src.repositories.paper import PaperRepository
from src.services.cache.factory import bump_corpus_generation
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.opensearch.factory import make_opensearch_client_fresh

from .indexing import MAX_PAPERS_PER_RUN, index_pending_papers

logger = logging.getLogger(__name__)


async def drain_pending(session, make_indexing_service: Callable, batch_size: int = MAX_PAPERS_PER_RUN) -> dict:
    """Index pending papers batch by batch until none are left or a batch makes no progress.

    Papers that keep failing stay pending (the next scheduled run retries them);
    stopping on a batch that marks nothing keeps them from looping forever.
    """
    totals = {"batches": 0, "papers_marked_indexed": 0, "failed_arxiv_ids": []}
    while True:
        stats = await index_pending_papers(session, make_indexing_service(), limit=batch_size)
        totals["batches"] += 1
        totals["papers_marked_indexed"] += stats["papers_marked_indexed"]
        totals["failed_arxiv_ids"].extend(stats["failed_arxiv_ids"])
        if stats["papers_processed"] == 0 or stats["papers_marked_indexed"] == 0:
            break
        logger.info(f"Rebuild progress: {totals['papers_marked_indexed']} papers indexed so far")
    return totals


def rebuild_search_index(**context) -> dict:
    """Airflow task: mark every paper for re-indexing, then index them all."""
    params = context.get("params") or {}
    recreate = bool(params.get("recreate_index", False))

    if recreate:
        logger.warning("Recreating the search index: search is unavailable until the rebuild completes")
        make_opensearch_client_fresh().setup_indices(force=True)

    database = make_database()
    try:
        with database.get_session() as session:
            repo = PaperRepository(session)
            reset = repo.reset_index_watermark()
            session.commit()
            logger.info(f"Marked {reset} papers for re-indexing ({repo.count_pending_index()} pending in total)")

            totals = asyncio.run(drain_pending(session, make_hybrid_indexing_service))
            remaining = repo.count_pending_index()
    finally:
        database.teardown()

    bump_corpus_generation(get_settings())
    result = {**totals, "papers_reset": reset, "still_pending": remaining, "index_recreated": recreate}
    logger.info(f"Rebuild finished: {result}")
    if remaining:
        logger.warning(f"{remaining} papers are still pending after the rebuild; the daily indexing task will retry them")
    return result
