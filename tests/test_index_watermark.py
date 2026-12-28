"""The indexed_version watermark decides which papers get (re)indexed.

Runs the real repository and Airflow task logic against in-memory SQLite.
"""

import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from src.db.interfaces.postgresql import Base
from src.models.paper import Paper
from src.repositories.paper import PaperRepository

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "airflow" / "dags"))
from arxiv_ingestion.indexing import index_pending_papers  # noqa: E402


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        yield session


def add_paper(session, arxiv_id: str) -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id,
        title="t",
        authors=["a"],
        abstract="b",
        categories=["cs.AI"],
        published_date=datetime(2024, 1, 1),
        pdf_url="u",
    )
    session.add(paper)
    session.commit()
    # Reload so timestamps are the stored values, as they are when the task reads
    # papers from the database (the in-memory default is timezone-aware; the
    # column is naive).
    session.refresh(paper)
    return paper


def pending_ids(session) -> set[str]:
    return {p.arxiv_id for p in PaperRepository(session).get_papers_pending_index()}


def edit(session, paper: Paper) -> None:
    """Change the paper the way an upsert does (an ORM UPDATE, which bumps version)."""
    paper.title = paper.title + " (revised)"
    session.commit()


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------


def test_new_paper_is_pending(session):
    add_paper(session, "p1")

    assert pending_ids(session) == {"p1"}


def test_marked_paper_is_no_longer_pending(session):
    paper = add_paper(session, "p1")

    assert PaperRepository(session).mark_indexed(paper.id, paper.version)
    session.commit()

    assert pending_ids(session) == set()


def test_marking_does_not_change_version_or_updated_at(session):
    paper = add_paper(session, "p1")
    version, updated_at = paper.version, paper.updated_at

    PaperRepository(session).mark_indexed(paper.id, version)
    session.commit()
    session.refresh(paper)

    assert (paper.version, paper.updated_at) == (version, updated_at)


def test_every_update_increments_version(session):
    paper = add_paper(session, "p1")
    first = paper.version

    edit(session, paper)
    edit(session, paper)

    assert paper.version == first + 2


def test_updated_paper_becomes_pending_again(session):
    paper = add_paper(session, "p1")
    PaperRepository(session).mark_indexed(paper.id, paper.version)
    session.commit()

    edit(session, paper)

    assert pending_ids(session) == {"p1"}


def test_update_within_same_clock_tick_is_still_detected(session):
    """Regression: with an updated_at watermark, an insert and an update that share
    a timestamp (wall clocks tick in ~1-15 ms steps) looked like the same version,
    so the newer content was never re-indexed."""
    paper = add_paper(session, "p1")
    indexed_version, frozen_time = paper.version, paper.updated_at
    PaperRepository(session).mark_indexed(paper.id, indexed_version)
    session.commit()

    paper.title = "revised in the same clock tick"
    paper.updated_at = frozen_time  # simulate a timestamp collision
    session.commit()

    assert pending_ids(session) == {"p1"}


def test_change_during_indexing_is_not_lost(session):
    """If the paper changes after we read it, marking the old version must fail."""
    paper = add_paper(session, "p1")
    version_being_indexed = paper.version
    edit(session, paper)  # concurrent update lands while indexing

    marked = PaperRepository(session).mark_indexed(paper.id, version_being_indexed)
    session.commit()

    assert marked is False
    assert pending_ids(session) == {"p1"}


# ---------------------------------------------------------------------------
# Airflow task logic
# ---------------------------------------------------------------------------


async def index_one_by_one(service, docs):
    return {doc["arxiv_id"]: await service.index_paper(doc) for doc in docs}


def fake_indexing_service(failing: set[str] = frozenset()):
    async def index_paper(doc):
        errors = 1 if doc["arxiv_id"] in failing else 0
        return {
            "chunks_created": 3,
            "chunks_indexed": 0 if errors else 3,
            "embeddings_generated": 3,
            "errors": errors,
            "stale_chunks_deleted": 0,
        }

    service = MagicMock()
    service.index_paper = AsyncMock(side_effect=index_paper)
    service.index_papers = lambda docs: index_one_by_one(service, docs)
    service.embeddings_client.close = AsyncMock()
    return service


async def test_successful_papers_are_marked_and_failed_ones_stay_pending(session):
    add_paper(session, "ok")
    add_paper(session, "broken")

    stats = await index_pending_papers(session, fake_indexing_service(failing={"broken"}))

    assert stats["papers_marked_indexed"] == 1
    assert stats["failed_arxiv_ids"] == ["broken"]
    assert pending_ids(session) == {"broken"}


async def test_failed_paper_is_retried_on_next_run(session):
    add_paper(session, "flaky")
    await index_pending_papers(session, fake_indexing_service(failing={"flaky"}))

    service = fake_indexing_service()
    stats = await index_pending_papers(session, service)

    assert stats["papers_marked_indexed"] == 1
    service.index_paper.assert_awaited_once()
    assert pending_ids(session) == set()


async def test_nothing_is_reindexed_when_nothing_changed(session):
    add_paper(session, "p1")
    await index_pending_papers(session, fake_indexing_service())

    service = fake_indexing_service()
    stats = await index_pending_papers(session, service)

    assert stats["papers_processed"] == 0
    service.index_paper.assert_not_awaited()


async def test_index_is_refreshed_and_client_closed_even_on_crash(session):
    add_paper(session, "p1")
    service = fake_indexing_service()
    service.index_paper = AsyncMock(side_effect=ConnectionError("database connection lost"))

    with pytest.raises(ConnectionError):
        await index_pending_papers(session, service)

    service.refresh_index.assert_called_once()
    service.embeddings_client.close.assert_awaited_once()


async def test_paper_restricted_while_being_indexed_is_corrected_at_once(session):
    """The run read the old groups before the change, then wrote them over it."""
    add_paper(session, "p1")
    add_paper(session, "p2")
    service = fake_indexing_service()
    write = service.index_papers

    async def write_after_restriction(docs):
        paper = PaperRepository(session).get_by_arxiv_id("p1")
        paper.allowed_groups = ["legal"]
        session.commit()
        return await write(docs)

    service.index_papers = write_after_restriction

    stats = await index_pending_papers(session, service)

    service.opensearch_client.set_paper_groups.assert_called_once_with("p1", ["legal"])
    assert stats["access_corrected"] == 1
    assert pending_ids(session) == {"p1"}
