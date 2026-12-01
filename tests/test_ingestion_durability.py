"""Ingestion keeps finished work when interrupted, and Airflow is configured so a
long task cannot stall the scheduler."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from src.repositories.paper import PaperRepository

from tests.factories import api_paper, make_fetcher, parsed, sqlite_session, stored

ROOT = Path(__file__).resolve().parent.parent
FROM = datetime(2026, 11, 26, tzinfo=timezone.utc)
TO = datetime(2026, 11, 30, tzinfo=timezone.utc)


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


async def test_pdfs_parsed_before_an_interruption_are_kept(session):
    """Parsing takes minutes per PDF on CPU; a task killed part-way through a batch
    must not lose the PDFs that already finished."""
    fetcher = make_fetcher([api_paper("fast"), api_paper("slow")], max_pdfs_per_run=0)
    await fetcher.ingest_window(FROM, TO, session)  # store metadata only
    del fetcher._process_pdfs_batch  # use the real batch with a fake per-paper pipeline

    async def download_and_parse(paper, *args):
        if paper.arxiv_id == "fast":
            return parsed(paper)
        await asyncio.sleep(0.05)
        raise asyncio.CancelledError  # the task is killed while this one is still parsing

    fetcher._download_and_parse = download_and_parse
    fetcher.settings.arxiv.max_pdfs_per_run = 10

    with pytest.raises(asyncio.CancelledError):
        await fetcher.ingest_window(FROM, TO, session)

    papers = stored(session)
    assert papers["fast"].pdf_processed is True
    assert papers["slow"].pdf_processed is False


def test_bulk_update_is_visible_on_loaded_objects(session):
    """Regression: bulk UPDATEs left loaded objects stale, so resetting
    pdf_attempts to 0 after a recorded failure was silently not written."""
    make_fetcher([])._store_papers_to_db([api_paper("p")], {}, session)
    paper = stored(session)["p"]

    PaperRepository(session).record_pdf_failure(paper.id, "boom", permanent=False)
    session.commit()

    assert (paper.pdf_attempts, paper.pdf_last_error) == (1, "boom")  # no expire/refresh needed


# ---------------------------------------------------------------------------
# Airflow deployment configuration
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def airflow_service() -> dict:
    compose = yaml.safe_load((ROOT / "compose.yml").read_text())
    service = compose["services"]["airflow"]
    service["env"] = dict(entry.split("=", 1) for entry in service["environment"])
    return service


def test_airflow_runs_tasks_outside_the_scheduler(airflow_service):
    """The SequentialExecutor runs each task inside the scheduler process, which
    then stops heartbeating for the whole task."""
    assert airflow_service["env"]["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor"


def test_airflow_metadata_lives_in_its_own_postgres_database(airflow_service):
    """Not SQLite (single writer, lost on container recreate), and not the app's
    database (both use an alembic_version table)."""
    conn = airflow_service["env"]["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"]
    assert conn.startswith("postgresql")
    assert conn.rsplit("/", 1)[1] == "airflow"


def test_airflow_healthcheck_covers_the_scheduler(airflow_service):
    assert "scheduler" in " ".join(airflow_service["healthcheck"]["test"])


def test_airflow_can_import_the_src_package(airflow_service):
    assert airflow_service["env"]["PYTHONPATH"].split("  #")[0].strip() == "/opt/airflow"
