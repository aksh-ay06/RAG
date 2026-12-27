"""The daily report shows queued work, so the per-run limits can be tuned."""

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from src.models.paper import Paper
from src.repositories.paper import PaperRepository

from tests.factories import sqlite_session

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "airflow" / "dags"))
from arxiv_ingestion.reporting import backlog_report  # noqa: E402

# 2 papers per hourly run
ARXIV = SimpleNamespace(pdf_backlog_minutes=0.1, rate_limit_delay=3, max_pdf_attempts=3)


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


def add(session, arxiv_id, processed=False, attempts=0, permanent=False):
    session.add(
        Paper(
            arxiv_id=arxiv_id, title="t", authors=[], abstract="a", categories=[],
            published_date=datetime(2026, 11, 27, tzinfo=timezone.utc), pdf_url="u",
            pdf_processed=processed, pdf_attempts=attempts, pdf_failed_permanently=permanent,
        )
    )
    session.commit()


def test_backlog_counts(session):
    add(session, "pending-1")
    add(session, "pending-2", attempts=2)
    add(session, "pending-3")
    add(session, "done", processed=True)
    add(session, "too-big", permanent=True)
    add(session, "exhausted", attempts=3)

    report = backlog_report(PaperRepository(session), ARXIV)

    assert report["pdfs_pending"] == 3
    assert report["pdfs_given_up"] == 2
    assert report["pdf_runs_to_drain"] == 2  # 3 pending at 2 per run
    assert report["papers_pending_index"] == 6  # nothing indexed yet


def test_backlog_count_matches_what_the_backlog_query_returns(session):
    for i in range(5):
        add(session, f"p{i}", attempts=i)  # attempts 3 and 4 are exhausted
    repo = PaperRepository(session)

    assert repo.count_pdf_backlog(3) == len(repo.get_pdf_backlog(limit=100, max_attempts=3)) == 3


def test_warns_when_the_backlog_is_not_being_cleared(session, caplog):
    for i in range(97):
        add(session, f"p{i}")

    with caplog.at_level(logging.WARNING):
        report = backlog_report(PaperRepository(session), ARXIV)

    assert report["pdf_runs_to_drain"] == 49
    assert "arxiv_pdf_backlog" in caplog.text
