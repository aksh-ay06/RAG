"""Rolling-window ingestion: window maths, and re-scans that cost no PDF work.

Runs the real MetadataFetcher and repository against in-memory SQLite, with the
arXiv API and the PDF pipeline replaced by fakes.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.interfaces.postgresql import Base
from src.models.paper import Paper
from src.repositories.paper import PaperRepository
from src.schemas.arxiv.paper import ArxivPaper
from src.schemas.pdf_parser.models import ArxivMetadata, ParsedPaper, ParserType, PdfContent
from src.services.metadata_fetcher import MetadataFetcher

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "airflow" / "dags"))
from arxiv_ingestion.fetching import compute_fetch_window  # noqa: E402

UTC = timezone.utc


# ---------------------------------------------------------------------------
# Window computation. DAG schedule: Mon-Fri 06:00 UTC.
# ---------------------------------------------------------------------------


def monday_run_context(prev_success_start: datetime | None) -> dict:
    # The Monday 06:00 run covers Fri 06:00 -> Mon 06:00.
    return {
        "data_interval_start": datetime(2026, 11, 27, 6, tzinfo=UTC),  # Friday
        "data_interval_end": datetime(2026, 11, 30, 6, tzinfo=UTC),  # Monday
        "prev_data_interval_start_success": prev_success_start,
    }


def test_window_spans_friday_and_saturday_submissions():
    # Previous success: Friday's run, whose interval started Thursday 06:00.
    start, end = compute_fetch_window(monday_run_context(datetime(2026, 11, 26, 6, tzinfo=UTC)), overlap_days=3)

    friday = datetime(2026, 11, 27, 18, tzinfo=UTC)
    saturday = datetime(2026, 11, 28, 12, tzinfo=UTC)
    assert start <= friday < end
    assert start <= saturday < end


def test_window_rescans_overlap_before_last_success():
    prev = datetime(2026, 11, 26, 6, tzinfo=UTC)

    start, _ = compute_fetch_window(monday_run_context(prev), overlap_days=3)

    assert start == prev - timedelta(days=3)


def test_window_grows_to_cover_failed_or_paused_runs():
    # Last success was over a week ago, e.g. the DAG was paused.
    prev = datetime(2026, 11, 18, 6, tzinfo=UTC)

    start, end = compute_fetch_window(monday_run_context(prev), overlap_days=3)

    assert start == datetime(2026, 11, 15, 6, tzinfo=UTC)
    assert end == datetime(2026, 11, 30, 6, tzinfo=UTC)


def test_first_run_falls_back_to_its_own_interval():
    start, _ = compute_fetch_window(monday_run_context(None), overlap_days=3)

    assert start == datetime(2026, 11, 24, 6, tzinfo=UTC)  # Friday 06:00 - 3 days


def test_window_without_airflow_context_uses_now():
    now = datetime(2026, 11, 30, 12, tzinfo=UTC)

    start, end = compute_fetch_window({}, overlap_days=3, now=now)

    assert end == now
    assert start == now - timedelta(days=4)


# ---------------------------------------------------------------------------
# ingest_window
# ---------------------------------------------------------------------------

FROM = datetime(2026, 11, 26, tzinfo=UTC)
TO = datetime(2026, 11, 30, tzinfo=UTC)


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        yield session


def api_paper(arxiv_id: str, day: int = 27) -> ArxivPaper:
    return ArxivPaper(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        authors=["Ada"],
        abstract="Abstract",
        categories=["cs.AI"],
        published_date=f"2026-11-{day:02d}T10:00:00Z",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


def parsed(paper: ArxivPaper) -> ParsedPaper:
    return ParsedPaper(
        arxiv_metadata=ArxivMetadata(**paper.model_dump()),
        pdf_content=PdfContent(raw_text=f"Full text of {paper.arxiv_id}", parser_used=ParserType.DOCLING),
    )


def make_fetcher(window_papers: list[ArxivPaper], unparseable: set[str] = frozenset()) -> MetadataFetcher:
    arxiv_client = MagicMock()
    arxiv_client.fetch_papers_in_window = AsyncMock(return_value=(window_papers, len(window_papers)))
    fetcher = MetadataFetcher(
        arxiv_client=arxiv_client,
        pdf_parser=MagicMock(),
        pdf_cache_dir=Path("unused"),
        settings=SimpleNamespace(arxiv=SimpleNamespace(max_pdfs_per_run=10)),
    )

    async def process(papers):
        ok = {p.arxiv_id: parsed(p) for p in papers if p.arxiv_id not in unparseable}
        return {"downloaded": len(papers), "parsed": len(ok), "parsed_papers": ok, "errors": []}

    fetcher._process_pdfs_batch = AsyncMock(side_effect=process)
    return fetcher


def stored(session) -> dict[str, Paper]:
    return {p.arxiv_id: p for p in session.query(Paper).all()}


async def test_stores_metadata_and_parses_new_papers(session):
    fetcher = make_fetcher([api_paper("a"), api_paper("b")])

    stats = await fetcher.ingest_window(FROM, TO, session)

    papers = stored(session)
    assert set(papers) == {"a", "b"}
    assert all(p.pdf_processed and p.raw_text for p in papers.values())
    assert stats["papers_new"] == 2
    assert stats["pdfs_parsed"] == 2


async def test_rescanning_same_window_does_no_pdf_work(session):
    window = [api_paper("a"), api_paper("b")]
    await make_fetcher(window).ingest_window(FROM, TO, session)
    versions = {k: p.version for k, p in stored(session).items()}

    fetcher = make_fetcher(window)
    stats = await fetcher.ingest_window(FROM, TO, session)

    assert stats["papers_new"] == 0
    assert stats["pdfs_attempted"] == 0
    fetcher._process_pdfs_batch.assert_not_awaited()
    assert len(stored(session)) == 2
    # Untouched rows: nothing becomes pending for re-indexing.
    session.expire_all()
    assert {k: p.version for k, p in stored(session).items()} == versions


async def test_late_announced_paper_is_picked_up_by_overlapping_window(session):
    await make_fetcher([api_paper("on-time")]).ingest_window(FROM, TO, session)

    # Next run: same submission dates re-scanned; a straggler is now announced.
    stats = await make_fetcher([api_paper("on-time"), api_paper("straggler")]).ingest_window(FROM, TO, session)

    assert stats["papers_new"] == 1
    assert set(stored(session)) == {"on-time", "straggler"}
    assert stored(session)["straggler"].pdf_processed


async def test_failed_parse_stays_in_backlog_and_is_retried(session):
    await make_fetcher([api_paper("flaky")], unparseable={"flaky"}).ingest_window(FROM, TO, session)
    paper = stored(session)["flaky"]
    assert paper.pdf_processed is False

    fetcher = make_fetcher([], unparseable=set())  # paper no longer in the window
    stats = await fetcher.ingest_window(FROM, TO, session)

    assert stats["pdfs_parsed"] == 1
    session.expire_all()
    assert stored(session)["flaky"].pdf_processed is True


async def test_pdf_backlog_is_bounded_and_newest_first(session):
    window = [api_paper(f"p{day}", day=day) for day in range(20, 26)]
    fetcher = make_fetcher(window)
    fetcher.settings.arxiv.max_pdfs_per_run = 2

    stats = await fetcher.ingest_window(FROM, TO, session)

    assert stats["papers_new"] == 6  # metadata for everything
    assert stats["pdfs_attempted"] == 2
    processed = {k for k, p in stored(session).items() if p.pdf_processed}
    assert processed == {"p25", "p24"}


async def test_parsed_pdf_makes_paper_pending_for_reindex(session):
    """Metadata-only papers get indexed from the abstract; once the PDF is parsed the
    paper must be re-indexed with full text."""
    fetcher = make_fetcher([api_paper("a")])
    fetcher.settings.arxiv.max_pdfs_per_run = 0
    await fetcher.ingest_window(FROM, TO, session)
    repo = PaperRepository(session)
    paper = stored(session)["a"]
    session.refresh(paper)
    repo.mark_indexed(paper.id, paper.version)
    session.commit()
    assert repo.get_papers_pending_index() == []

    fetcher.settings.arxiv.max_pdfs_per_run = 10
    await fetcher.ingest_window(FROM, TO, session)

    assert [p.arxiv_id for p in repo.get_papers_pending_index()] == ["a"]
