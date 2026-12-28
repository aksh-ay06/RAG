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
from typing import Callable, Dict, List
from uuid import UUID

from src.config import get_settings
from src.db.factory import make_database
from src.repositories.paper import PaperRepository
from src.services.access import access_lock, apply_current_groups
from src.services.cache.factory import bump_corpus_generation
from src.services.indexing.factory import make_hybrid_indexing_service
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.factory import make_opensearch_client_fresh

from .indexing import LOAD_BATCH_SIZE, _paper_to_index_doc, drain_pending

logger = logging.getLogger(__name__)

# Abort the swap if more papers than this fail to index into the new index:
# swapping would drop them from search until the daily run retries them.
MAX_REBUILD_FAILURE_RATIO = 0.01


async def rebuild_into_new_index(
    session,
    opensearch_client: OpenSearchClient,
    make_indexing_service: Callable[[OpenSearchClient], object],
    batch_size: int = LOAD_BATCH_SIZE,
    max_failure_ratio: float = MAX_REBUILD_FAILURE_RATIO,
) -> dict:
    """Build a new physical index from PostgreSQL and swap it in behind the alias.

    The old index serves searches until the swap, which is a single atomic alias
    update. Afterwards each paper's watermark is the version written to the new
    index, so papers that changed during the rebuild (or failed) become pending
    and the next daily run brings them up to date. Access changes do not wait for
    that: they are applied to the new index before it starts serving.

    :raises RuntimeError: if too many papers fail; the new index is deleted and
        the old one keeps serving
    """
    repo = PaperRepository(session)
    papers_per_batch = get_settings().indexing.papers_per_batch
    new_index = opensearch_client.create_physical_index()
    target = opensearch_client.for_index(new_index)
    indexed: Dict[UUID, int] = {}
    written_groups: Dict[UUID, List[str]] = {}  # failed papers too: some of their chunks may be in
    failed = []

    try:
        for batch in repo.iter_papers(batch_size):
            service = make_indexing_service(target)
            try:
                for start in range(0, len(batch), papers_per_batch):
                    papers = batch[start : start + papers_per_batch]
                    versions = {paper.id: paper.version for paper in papers}  # being written to the new index
                    written_groups.update({paper.id: paper.allowed_groups for paper in papers})
                    results = await service.index_papers([_paper_to_index_doc(paper) for paper in papers])
                    for paper in papers:
                        if results[paper.arxiv_id]["errors"]:
                            failed.append(paper.arxiv_id)
                        else:
                            indexed[paper.id] = versions[paper.id]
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
        with access_lock(session):  # no access change may fall between the check and the swap
            apply_current_groups(session, target, written_groups)
            opensearch_client.point_alias_at(new_index)
    except BaseException:
        try:
            opensearch_client.delete_physical_index(new_index)
        except Exception as cleanup_error:
            logger.warning(f"Could not delete abandoned index {new_index}: {cleanup_error}")
        raise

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
