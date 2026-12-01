"""Paper writes: per-paper transactions, arXiv revisions, and PDF retry limits."""

from datetime import datetime, timezone

import pytest
from sqlalchemy.exc import IntegrityError

from src.exceptions import PDFDownloadTimeoutError, PDFParsingException, PDFTooManyPagesError, PipelineException
from src.repositories.paper import PaperRepository
from src.services.metadata_fetcher import is_permanent_pdf_failure
from src.utils.arxiv_ids import pdf_url, split_version, strip_version
from tests.factories import api_paper, make_fetcher, parsed, sqlite_session, stored

FROM = datetime(2026, 11, 26, tzinfo=timezone.utc)
TO = datetime(2026, 11, 30, tzinfo=timezone.utc)


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


def pending_index(session) -> set[str]:
    return {p.arxiv_id for p in PaperRepository(session).get_papers_pending_index()}


def mark_all_indexed(session) -> None:
    repo = PaperRepository(session)
    for paper in stored(session).values():
        repo.mark_indexed(paper.id, paper.version)
    session.commit()


# ---------------------------------------------------------------------------
# arXiv IDs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2401.00001v2", ("2401.00001", 2)),
        ("2401.00001", ("2401.00001", None)),
        ("cs/0112017v1", ("cs/0112017", 1)),
        ("solv-int/9901001v3", ("solv-int/9901001", 3)),  # old buggy split("v") gave "sol"
        ("2401.00001v10", ("2401.00001", 10)),
    ],
)
def test_split_version(raw, expected):
    assert split_version(raw) == expected
    assert strip_version(raw) == expected[0]


def test_pdf_url_points_to_latest_revision():
    assert pdf_url("2401.00001v2") == "https://arxiv.org/pdf/2401.00001.pdf"


# ---------------------------------------------------------------------------
# Revisions
# ---------------------------------------------------------------------------


async def test_new_revision_updates_paper_instead_of_duplicating(session):
    await make_fetcher([api_paper("p1", version=1)]).ingest_window(FROM, TO, session)
    mark_all_indexed(session)

    stats = await make_fetcher([api_paper("p1", version=2, title="Revised title")], max_pdfs_per_run=0).ingest_window(
        FROM, TO, session
    )

    papers = stored(session)
    assert list(papers) == ["p1"]
    assert papers["p1"].arxiv_version == 2
    assert papers["p1"].title == "Revised title"
    assert papers["p1"].pdf_processed is False  # new revision's PDF must be parsed
    assert papers["p1"].raw_text == "Full text of p1"  # old text stays searchable meanwhile
    assert stats["papers_revised"] == 1
    assert pending_index(session) == {"p1"}


async def test_same_or_older_revision_is_ignored(session):
    await make_fetcher([api_paper("p1", version=2)]).ingest_window(FROM, TO, session)
    mark_all_indexed(session)

    for version in (2, 1):
        stats = await make_fetcher([api_paper("p1", version=version, title="stale")]).ingest_window(FROM, TO, session)
        assert stats["papers_revised"] == 0

    assert stored(session)["p1"].title == "Paper p1"
    assert pending_index(session) == set()


# ---------------------------------------------------------------------------
# PDF failures and retry limits
# ---------------------------------------------------------------------------


def test_failure_classification():
    assert is_permanent_pdf_failure(PDFTooManyPagesError("40 pages"))
    wrapped = PipelineException("pipeline")
    wrapped.__cause__ = PDFTooManyPagesError("40 pages")
    assert is_permanent_pdf_failure(wrapped)
    assert not is_permanent_pdf_failure(PDFDownloadTimeoutError("timeout"))
    assert not is_permanent_pdf_failure(PDFParsingException("docling crashed"))


async def test_permanent_failure_leaves_backlog_immediately(session):
    fetcher = make_fetcher([api_paper("huge")], failures={"huge": PDFTooManyPagesError("120 pages")})
    await fetcher.ingest_window(FROM, TO, session)

    paper = stored(session)["huge"]
    assert paper.pdf_failed_permanently is True
    assert "120 pages" in paper.pdf_last_error
    assert PaperRepository(session).get_pdf_backlog(limit=10, max_attempts=3) == []


async def test_transient_failures_retry_up_to_limit(session):
    failures = {"flaky": PDFDownloadTimeoutError("timeout")}
    for _ in range(3):
        await make_fetcher([api_paper("flaky")], failures=failures, max_pdf_attempts=3).ingest_window(FROM, TO, session)

    fetcher = make_fetcher([api_paper("flaky")], failures=failures, max_pdf_attempts=3)
    stats = await fetcher.ingest_window(FROM, TO, session)

    assert stored(session)["flaky"].pdf_attempts == 3
    assert stats["pdfs_attempted"] == 0  # out of the backlog after 3 failures


async def test_failed_attempt_does_not_trigger_reindex(session):
    """Counting a failure is bookkeeping, not a content change."""
    await make_fetcher([api_paper("p1")], failures={"p1": PDFParsingException("x")}).ingest_window(FROM, TO, session)
    mark_all_indexed(session)

    await make_fetcher([api_paper("p1")], failures={"p1": PDFParsingException("x")}).ingest_window(FROM, TO, session)

    assert stored(session)["p1"].pdf_attempts == 2
    assert pending_index(session) == set()


async def test_success_after_failure_resets_attempts(session):
    await make_fetcher([api_paper("p1")], failures={"p1": PDFParsingException("x")}).ingest_window(FROM, TO, session)

    await make_fetcher([api_paper("p1")]).ingest_window(FROM, TO, session)

    paper = stored(session)["p1"]
    assert (paper.pdf_processed, paper.pdf_attempts, paper.pdf_last_error) == (True, 0, None)


# ---------------------------------------------------------------------------
# Transactions (#6)
# ---------------------------------------------------------------------------


async def test_one_failing_paper_does_not_abort_the_batch(session, monkeypatch):
    original_create = PaperRepository.create

    def flaky_create(self, paper):
        if paper.arxiv_id == "bad":
            self.session.flush()
            raise IntegrityError("INSERT", {}, Exception("simulated constraint violation"))
        return original_create(self, paper)

    monkeypatch.setattr(PaperRepository, "create", flaky_create)
    window = [api_paper("a"), api_paper("bad"), api_paper("c")]

    stats = await make_fetcher(window, max_pdfs_per_run=0).ingest_window(FROM, TO, session)

    assert set(stored(session)) == {"a", "c"}
    assert stats["papers_new"] == 2
    assert stats["papers_failed_to_store"] == 1


def test_repository_does_not_commit(session):
    from src.schemas.arxiv.paper import PaperCreate

    PaperRepository(session).create(
        PaperCreate(
            arxiv_id="x", title="t", authors=[], abstract="a", categories=[], published_date=FROM, pdf_url="u"
        )
    )
    session.rollback()

    assert stored(session) == {}


def test_refetch_without_parse_keeps_stored_content(session):
    """The single-shot (notebook) path must not wipe parsed text when a later
    fetch does not parse the PDF."""
    fetcher = make_fetcher([])
    paper = api_paper("p1")
    fetcher._store_papers_to_db([paper], {"p1": parsed(paper)}, session)

    fetcher._store_papers_to_db([paper], {}, session)

    row = stored(session)["p1"]
    assert (row.pdf_processed, row.raw_text) == (True, "Full text of p1")
