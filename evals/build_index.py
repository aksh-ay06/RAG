"""Load the corpus into PostgreSQL and index it with the project's own pipeline.

    uv run alembic upgrade head && uv run python -m evals.build_index
"""

import asyncio
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from evals.common import groups_for, load, save_result

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "airflow" / "dags"))

from arxiv_ingestion.indexing import drain_pending  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db.factory import make_database  # noqa: E402
from src.models.paper import Paper  # noqa: E402
from src.repositories.paper import PaperRepository  # noqa: E402
from src.services.indexing.factory import make_hybrid_indexing_service  # noqa: E402
from src.services.opensearch.factory import make_opensearch_client  # noqa: E402


def main() -> None:
    logging.disable(logging.INFO)
    corpus = load("corpus")
    opensearch = make_opensearch_client()
    opensearch.setup_indices()
    database = make_database()
    with database.get_session() as session:
        existing = {row[0] for row in session.query(Paper.arxiv_id)}
        session.add_all(
            Paper(
                arxiv_id=row["id"], title=row["title"], abstract=row["abstract"], authors=[], categories=["cs"],
                published_date=datetime(2024, 1, 1, tzinfo=timezone.utc), pdf_url="", allowed_groups=groups_for(row["id"]),
            )
            for row in corpus
            if row["id"] not in existing
        )  # fmt: skip
        session.commit()

        pending = PaperRepository(session).count_pending_index()
        started = time.monotonic()
        totals = asyncio.run(drain_pending(session, make_hybrid_indexing_service, batch_size=1000))
        seconds = time.monotonic() - started
    opensearch.refresh_index()
    stats = opensearch.get_index_stats()
    save_result(
        "indexing",
        {
            "papers_pending_at_start": pending,
            "papers_indexed": totals["papers_marked_indexed"],
            "failed": len(totals["failed_arxiv_ids"]),
            "seconds": round(seconds, 1),
            "papers_per_second": round(totals["papers_marked_indexed"] / seconds, 1),
            "papers_per_batch": get_settings().indexing.papers_per_batch,
            "chunks_in_index": stats["document_count"],
            "index_size_mb": round(stats["size_in_bytes"] / 1e6, 1),
        },
    )


if __name__ == "__main__":
    main()
