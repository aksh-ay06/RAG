import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from .common import get_cached_services

logger = logging.getLogger(__name__)


def compute_fetch_window(context: dict, overlap_days: int, now: Optional[datetime] = None) -> Tuple[datetime, datetime]:
    """Submission-date window to scan this run, in UTC.

    The window ends at this run's data interval end and starts ``overlap_days``
    before the last *successful* run's interval start. Re-scanning that overlap is
    what makes ingestion complete:
    - arXiv only exposes papers once announced (Sun-Thu 20:00 ET), and papers
      submitted after the daily cutoff are announced a day later, so a submission
      date has to be queried again after its stragglers are published;
    - Friday and Saturday submissions are announced on Sunday and Monday nights,
      and are covered because the window spans them rather than single days;
    - if runs fail or the DAG is paused, the window grows to cover the gap.
    Re-fetching known papers is cheap: they are skipped before any PDF work.
    """
    now = now or datetime.now(timezone.utc)
    window_end = context.get("data_interval_end") or now
    anchor = context.get("prev_data_interval_start_success") or context.get("data_interval_start") or window_end - timedelta(days=1)
    return anchor - timedelta(days=overlap_days), window_end


async def run_paper_ingestion_pipeline(from_dt: datetime, to_dt: datetime) -> dict:
    """Ingest papers submitted in [from_dt, to_dt] and drain part of the PDF backlog."""
    _, _, database, metadata_fetcher, _ = get_cached_services()

    with database.get_session() as session:
        return await metadata_fetcher.ingest_window(from_dt=from_dt, to_dt=to_dt, db_session=session)


def drain_pdf_backlog(**context) -> dict:
    """Read papers whose PDF is still waiting, for up to ARXIV__PDF_BACKLOG_MINUTES."""
    _, _, database, metadata_fetcher, _ = get_cached_services()
    max_seconds = metadata_fetcher.settings.arxiv.pdf_backlog_minutes * 60

    with database.get_session() as session:
        stats = asyncio.run(metadata_fetcher.drain_pdf_backlog(session, max_seconds))
    logger.info(f"PDF backlog run finished: {stats}")
    return stats


def fetch_daily_papers(**context):
    """Fetch recent arXiv papers and store them in PostgreSQL.

    This task:
    1. Computes a rolling submission-date window (see ``compute_fetch_window``)
    2. Fetches every paper in it from the arXiv API (paginated)
    3. Stores metadata for papers not seen before
    4. Downloads and parses a bounded batch of unparsed PDFs with Docling

    Note: OpenSearch indexing is handled by a separate dedicated task
    """
    arxiv_client, _, _, metadata_fetcher, _ = get_cached_services()
    from_dt, to_dt = compute_fetch_window(context, overlap_days=metadata_fetcher.settings.arxiv.fetch_overlap_days)
    logger.info(f"Fetching {arxiv_client.search_category} papers submitted {from_dt:%Y-%m-%d %H:%M} to {to_dt:%Y-%m-%d %H:%M} UTC")

    results = asyncio.run(run_paper_ingestion_pipeline(from_dt, to_dt))

    logger.info(
        f"Fetch complete: {results['papers_fetched']}/{results['api_total']} papers in window, "
        f"{results['papers_new']} new, {results['pdfs_parsed']}/{results['pdfs_attempted']} PDFs parsed"
    )

    # Kept for the daily report, which reads "date"
    results["date"] = f"{from_dt:%Y-%m-%d} to {to_dt:%Y-%m-%d}"
    ti = context.get("ti")
    if ti:
        ti.xcom_push(key="fetch_results", value=results)

    return results
