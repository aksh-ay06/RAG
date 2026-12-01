"""Full index rebuild from PostgreSQL (#8)."""

import sys
from pathlib import Path

import pytest

from src.repositories.paper import PaperRepository
from tests.factories import sqlite_session, stored
from tests.test_index_watermark import add_paper, fake_indexing_service

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "airflow" / "dags"))
from arxiv_ingestion.reindex import drain_pending  # noqa: E402


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


def index_all(session) -> None:
    repo = PaperRepository(session)
    for paper in stored(session).values():
        repo.mark_indexed(paper.id, paper.version)
    session.commit()


def test_reset_marks_every_paper_pending_without_changing_versions(session):
    for arxiv_id in ("a", "b", "c"):
        add_paper(session, arxiv_id)
    index_all(session)
    versions = {k: p.version for k, p in stored(session).items()}
    repo = PaperRepository(session)

    assert repo.reset_index_watermark() == 3
    session.commit()

    assert repo.count_pending_index() == 3
    assert {k: p.version for k, p in stored(session).items()} == versions


async def test_drain_indexes_everything_across_batches(session):
    for i in range(5):
        add_paper(session, f"p{i}")

    totals = await drain_pending(session, fake_indexing_service, batch_size=2)

    assert totals["papers_marked_indexed"] == 5
    assert PaperRepository(session).count_pending_index() == 0


async def test_drain_stops_when_a_batch_makes_no_progress(session):
    add_paper(session, "broken")

    totals = await drain_pending(session, lambda: fake_indexing_service(failing={"broken"}), batch_size=2)

    assert totals["batches"] == 1  # does not loop forever on a paper that keeps failing
    assert totals["failed_arxiv_ids"] == ["broken"]
