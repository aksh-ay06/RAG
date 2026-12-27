import json
import logging
from datetime import datetime

from src.config import get_settings
from src.repositories.paper import PaperRepository

from .common import get_cached_services

logger = logging.getLogger(__name__)


# The hourly arxiv_pdf_backlog DAG should clear any backlog within this many runs (two
# days). A larger one means it is paused, failing, or slower than papers arrive.
BACKLOG_WARNING_RUNS = 48


def backlog_report(repo: PaperRepository, arxiv_settings) -> dict:
    """Work still queued, and how many hourly backlog runs the PDFs need."""
    pdfs_pending = repo.count_pdf_backlog(arxiv_settings.max_pdf_attempts)
    per_run = max(int(arxiv_settings.pdf_backlog_minutes * 60 / arxiv_settings.rate_limit_delay), 1)
    runs_to_drain = -(-pdfs_pending // per_run)  # ceiling division
    report = {
        "pdfs_pending": pdfs_pending,
        "pdfs_given_up": repo.count_pdf_given_up(arxiv_settings.max_pdf_attempts),
        "pdf_runs_to_drain": runs_to_drain,
        "papers_pending_index": repo.count_pending_index(),
    }
    if runs_to_drain > BACKLOG_WARNING_RUNS:
        logger.warning(
            f"PDF backlog of {pdfs_pending} needs {runs_to_drain} hourly runs at {per_run} per run; "
            f"check that the arxiv_pdf_backlog DAG is running"
        )
    return report


def generate_daily_report(**context):
    """Generate a daily report of the ingestion pipeline results.

    Collects statistics from all previous tasks and generates a summary report.
    """
    logger.info("Generating daily ingestion report")

    ti = context.get("ti")
    if not ti:
        logger.warning("No task instance available, generating basic report")
        return {"status": "basic_report", "message": "No task instance for XCom data"}

    fetch_stats = ti.xcom_pull(task_ids="fetch_daily_papers", key="fetch_results") or {}
    hybrid_stats = ti.xcom_pull(task_ids="index_papers_hybrid", key="hybrid_index_stats") or {}

    report = {
        "execution_date": context.get("execution_date", datetime.now()).isoformat(),
        "fetch_statistics": {
            "papers_fetched": fetch_stats.get("papers_fetched", 0),
            "api_total": fetch_stats.get("api_total", 0),
            "papers_new": fetch_stats.get("papers_new", 0),
            "papers_revised": fetch_stats.get("papers_revised", 0),
            "papers_recently_updated": fetch_stats.get("papers_recently_updated", 0),
            "pdfs_parsed": fetch_stats.get("pdfs_parsed", 0),
            "pdfs_attempted": fetch_stats.get("pdfs_attempted", 0),
            "papers_stored": fetch_stats.get("papers_stored", 0),
            "target_date": fetch_stats.get("date", "unknown"),
        },
        "indexing_statistics": {
            "papers_processed": hybrid_stats.get("papers_processed", 0),
            "chunks_created": hybrid_stats.get("total_chunks_created", 0),
            "chunks_indexed": hybrid_stats.get("total_chunks_indexed", 0),
            "embeddings_generated": hybrid_stats.get("total_embeddings_generated", 0),
        },
        "pipeline_status": "success" if fetch_stats and hybrid_stats else "partial",
    }

    try:
        _arxiv_client, _pdf_parser, database, _metadata_fetcher, opensearch_client = get_cached_services()

        with database.get_session() as session:
            from sqlalchemy import func
            from src.models.paper import Paper

            total_papers = session.query(func.count(Paper.id)).scalar()
            report["database_statistics"] = {"total_papers": total_papers}
            report["backlog"] = backlog_report(PaperRepository(session), get_settings().arxiv)

        if opensearch_client.health_check():
            try:
                stats = opensearch_client.get_index_stats()
                report["opensearch_statistics"] = {
                    "index_name": opensearch_client.index_name,
                    "physical_indices": stats.get("physical_indices", []),
                    "document_count": stats["document_count"],
                    "index_size_mb": round(stats.get("size_in_bytes", 0) / (1024 * 1024), 2),
                }
            except Exception as stats_error:
                logger.error(f"Failed to get OpenSearch statistics: {stats_error}")
                report["opensearch_statistics"] = {"index_name": opensearch_client.index_name, "error": str(stats_error)}
    except Exception as e:
        logger.exception(f"Failed to get statistics: {e}")
        report["error"] = str(e)

    logger.info("Daily Ingestion Report:")
    logger.info(json.dumps(report, indent=2))

    ti.xcom_push(key="daily_report", value=report)

    return report