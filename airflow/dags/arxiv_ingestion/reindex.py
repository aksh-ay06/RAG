"""Rebuild the OpenSearch index from PostgreSQL, the source of truth (#8).

Used after a mapping change, an embedding-model change, or to repair a damaged
index. Search stays available in both modes:

- In place (default): every paper is re-indexed through the alias. Indexing is
  idempotent (deterministic chunk IDs, stale chunks removed), so documents are
  replaced where they are.
- recreate_index: a new physical index is built side by side while the old one
  keeps serving, then the alias is swapped atomically. Needed for mapping or
  index-setting changes, which cannot be applied in place.

Both indexing tasks (this and the daily one) run in the single-slot
``search_index_writer`` pool, so the index has one writer at a time.
"""

import asyncio
import logging
from typing import Callable, Dict
from uuid import UUID

from src.config import get_settings
from src.db.factory import make_database
from src.repositories.paper import PaperRepository
from src.services.cache.factory import bump_corpus_generation
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.factory import make_opensearch_client_fresh

from .indexing import MAX_PAPERS_PER_RUN, _paper_to_index_doc, index_pending_papers

logger = logging.getLogger(__name__)

# Abort the swap if more papers than this fail to index into the new index:
# swapping would drop them from search until the daily run retries them.
MAX_REBUILD_FAILURE_RATIO = 0.01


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


async def rebuild_into_new_index(
    session,
    opensearch_client: OpenSearchClient,
    make_indexing_service: Callable[[OpenSearchClient], object],
    batch_size: int = MAX_PAPERS_PER_RUN,
    max_failure_ratio: float = MAX_REBUILD_FAILURE_RATIO,
) -> dict:
    """Build a new physical index from PostgreSQL and swap it in behind the alias.

    The old index serves searches until the swap, which is a single atomic alias
    update. Afterwards each paper's watermark is the version written to the new
    index, so papers that changed during the rebuild (or failed) become pending
    and the next daily run brings them up to date.

    :raises RuntimeError: if too many papers fail; the new index is deleted and
        the old one keeps serving
    """
    repo = PaperRepository(session)
    new_index = opensearch_client.create_physical_index()
    target = opensearch_client.for_index(new_index)
    indexed: Dict[UUID, int] = {}
    failed = []

    try:
        for batch in repo.iter_papers(batch_size):
            service = make_indexing_service(target)
            try:
                for paper in batch:
                    version = paper.version  # the version being written to the new index
                    result = await service.index_paper(_paper_to_index_doc(paper))
                    if result["errors"]:
                        failed.append(paper.arxiv_id)
                    else:
                        indexed[paper.id] = version
            finally:
                await service.embeddings_client.close()
            logger.info(f"Rebuild into {new_index}: {len(indexed)} indexed, {len(failed)} failed so far")

        attempted = len(indexed) + len(failed)
        if attempted and len(failed) / attempted > max_failure_ratio:
            raise RuntimeError(
                f"{len(failed)}/{attempted} papers failed to index (limit {max_failure_ratio:.0%}); "
                f"keeping the current index. First failures: {failed[:10]}"
            )
        target.refresh_index()
    except BaseException:
        try:
            opensearch_client.delete_physical_index(new_index)
        except Exception as cleanup_error:
            logger.warning(f"Could not delete abandoned index {new_index}: {cleanup_error}")
        raise

    opensearch_client.point_alias_at(new_index)
    repo.replace_index_watermarks(indexed)
    session.commit()
    return {"new_index": new_index, "papers_indexed": len(indexed), "failed_arxiv_ids": failed}


def rebuild_search_index(**context) -> dict:
    """Airflow task: rebuild the search index from PostgreSQL (see module docstring)."""
    params = context.get("params") or {}
    recreate = bool(params.get("recreate_index", False))
    opensearch_client = make_opensearch_client_fresh()
    opensearch_client.setup_indices(force=False)  # alias and RRF pipeline exist before writing

    database = make_database()
    try:
        with database.get_session() as session:
            repo = PaperRepository(session)
            if recreate:
                totals = asyncio.run(
                    rebuild_into_new_index(
                        session,
                        opensearch_client,
                        lambda target: make_hybrid_indexing_service(opensearch_client=target),
                    )
                )
            else:
                reset = repo.reset_index_watermark()
                session.commit()
                logger.info(f"Marked {reset} papers for re-indexing in place")
                totals = asyncio.run(drain_pending(session, make_hybrid_indexing_service))
            remaining = repo.count_pending_index()
    finally:
        database.teardown()

    bump_corpus_generation(get_settings())
    result = {**totals, "still_pending": remaining, "index_recreated": recreate}
    logger.info(f"Rebuild finished: {result}")
    if remaining:
        logger.warning(f"{remaining} papers are still pending after the rebuild; the daily indexing task will retry them")
    return result
