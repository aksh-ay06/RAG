import asyncio
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from dateutil import parser as date_parser
from sqlalchemy.orm import Session
from src.config import Settings
from src.exceptions import PDFDownloadException, PDFTooLargeError, PDFTooManyPagesError, PDFValidationError, PipelineException
from src.models.paper import Paper
from src.repositories.paper import PaperRepository
from src.schemas.arxiv.paper import ArxivPaper, PaperCreate
from src.schemas.pdf_parser.models import ArxivMetadata, ParsedPaper
from src.services.arxiv.client import ArxivClient
from src.services.pdf_parser.parser import PDFParserService
from src.services.pdf_parser.quick import QuickPdfParser

logger = logging.getLogger(__name__)

PdfOutcome = Union[ParsedPaper, Exception]

# Papers taken from the backlog at a time by drain_pdf_backlog.
BACKLOG_BATCH_SIZE = 50


def is_permanent_pdf_failure(error: BaseException) -> bool:
    """True if retrying cannot help: the PDF is missing, unusable, or over limits."""
    while error is not None:
        if isinstance(error, PDFValidationError):
            return True
        error = error.__cause__
    return False


class MetadataFetcher:
    """Fetches arXiv papers, processes their PDFs, and stores them in PostgreSQL.

    Every database write is committed per paper: a failure (constraint violation,
    concurrent update, bad data) rolls back that paper only and the rest of the
    batch continues. Papers that fail are picked up again by later runs.
    """

    def __init__(
        self,
        arxiv_client: ArxivClient,
        pdf_parser: PDFParserService,
        pdf_cache_dir: Optional[Path] = None,
        max_concurrent_downloads: int = 5,
        max_concurrent_parsing: int = 3,
        settings: Optional[Settings] = None,
        quick_parser: Optional[QuickPdfParser] = None,
    ):
        """
        :param arxiv_client: Client for arXiv API operations
        :param pdf_parser: Service for parsing PDF documents
        :param pdf_cache_dir: Directory for caching downloaded PDFs
        :param max_concurrent_downloads: Maximum concurrent PDF downloads
        :param max_concurrent_parsing: Maximum concurrent PDF parsing operations
        :param settings: Application settings (defaults to loaded settings)
        :param quick_parser: Text-only parser for the backlog, and for papers over Docling's limits
        """
        from src.config import get_settings

        self.arxiv_client = arxiv_client
        self.pdf_parser = pdf_parser
        self.pdf_cache_dir = pdf_cache_dir or self.arxiv_client.pdf_cache_dir
        self.max_concurrent_downloads = max_concurrent_downloads
        self.max_concurrent_parsing = max_concurrent_parsing
        self.settings = settings or get_settings()
        self.quick_parser = quick_parser

    # ------------------------------------------------------------------
    # Rolling-window ingestion (Airflow DAG)
    # ------------------------------------------------------------------

    async def ingest_window(
        self,
        from_dt: datetime,
        to_dt: datetime,
        db_session: Session,
        max_pdfs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Ingest every paper submitted in a time window, then drain the PDF backlog.

        Designed to be run repeatedly over overlapping windows (at-least-once):
        1. Fetch all papers in the window (paginated). Store new papers; for known
           papers, apply only new revisions. Re-scanning a window therefore costs
           API calls, not downloads, parsing, or re-embedding.
           Also fetch papers *updated* since the window start, to catch revisions of
           papers submitted long before the window (whose submittedDate is the v1
           date). Those apply to stored papers only; old papers are not backfilled.
        2. Download and parse up to ``max_pdfs`` papers from the backlog (no parsed
           PDF yet), newest first, across the whole table. Failures are counted;
           permanent ones and papers over the attempt limit leave the backlog.

        :returns: Ingestion statistics
        """
        max_pdfs = self.settings.arxiv.max_pdfs_per_run if max_pdfs is None else max_pdfs
        started = time.monotonic()
        repo = PaperRepository(db_session)

        papers, api_total = await self.arxiv_client.fetch_papers_in_window(from_dt, to_dt)
        updated = await self.arxiv_client.fetch_recently_updated(since=from_dt) if self.settings.arxiv.fetch_revisions else []
        metadata_stats = self._store_window_metadata(papers, updated, repo, db_session)
        logger.info(
            f"Window has {len(papers)} papers ({api_total} reported), {len(updated)} recently updated: "
            f"{metadata_stats['new']} new, {metadata_stats['revised']} revised, {metadata_stats['failed']} failed to store"
        )

        pdf_stats = {"attempted": 0, "downloaded": 0, "parsed": 0, "stored": 0, "errors": []}
        if max_pdfs:
            backlog = repo.get_pdf_backlog(limit=max_pdfs, max_attempts=self.settings.arxiv.max_pdf_attempts)
            pdf_stats = await self._process_backlog(backlog, repo, db_session)

        return {
            "window_from": from_dt.isoformat(),
            "window_to": to_dt.isoformat(),
            "papers_fetched": len(papers),
            "api_total": api_total,
            "papers_recently_updated": len(updated),
            "papers_new": metadata_stats["new"],
            "papers_revised": metadata_stats["revised"],
            "papers_failed_to_store": metadata_stats["failed"],
            "pdfs_attempted": pdf_stats["attempted"],
            "pdfs_downloaded": pdf_stats["downloaded"],
            "pdfs_parsed": pdf_stats["parsed"],
            "papers_stored": pdf_stats["stored"],
            "errors": pdf_stats["errors"],
            "processing_time": time.monotonic() - started,
        }

    async def drain_pdf_backlog(self, db_session: Session, max_seconds: float, batch_size: int = BACKLOG_BATCH_SIZE) -> Dict[str, Any]:
        """Read papers from the PDF backlog with the quick parser, newest first, until it
        is empty or ``max_seconds`` have passed (a started batch is finished).

        Each paper is tried once per call. If no download in a batch succeeds, arXiv is
        probably down: the run stops, and those failures do not count as attempts, or a
        few hours of downtime would make papers give up for good.
        """
        started = time.monotonic()
        repo = PaperRepository(db_session)
        totals = {"attempted": 0, "downloaded": 0, "parsed": 0, "stored": 0}
        tried: set = set()
        arxiv_unavailable = False

        while time.monotonic() - started < max_seconds:
            rows = repo.get_pdf_backlog(batch_size, self.settings.arxiv.max_pdf_attempts, exclude=tried)
            if not rows:
                break
            tried.update(row.id for row in rows)
            stats = await self._process_backlog(rows, repo, db_session, quick=True)
            for key in totals:
                totals[key] += stats[key]
            db_session.expunge_all()  # do not keep every full text of the run in memory
            logger.info(f"PDF backlog: {totals['stored']} of {totals['attempted']} papers stored so far")
            if not stats["downloaded"]:
                arxiv_unavailable = True
                logger.warning("No PDF in this batch could be downloaded; stopping until the next run")
                break

        return {**totals, "arxiv_unavailable": arxiv_unavailable, "processing_time": time.monotonic() - started}

    def _store_window_metadata(
        self, window_papers: List[ArxivPaper], updated_papers: List[ArxivPaper], repo: PaperRepository, session: Session
    ) -> Dict[str, int]:
        """Insert new papers from the window; apply newer revisions to stored papers.

        Papers that appear only in the recently-updated feed were submitted before
        the window: they are revised if already stored, and otherwise ignored.
        """
        in_window = {paper.arxiv_id: paper for paper in window_papers}
        # Same paper in both lists: the updated feed carries its latest revision.
        candidates = {**in_window, **{paper.arxiv_id: paper for paper in updated_papers}}
        known = repo.get_by_arxiv_ids(list(candidates))
        stats = {"new": 0, "revised": 0, "failed": 0}

        for arxiv_id, paper in candidates.items():
            existing = known.get(arxiv_id)
            if existing is None:
                if arxiv_id not in in_window:
                    continue  # submitted before the window and never ingested: no backfill
                action, key = (lambda p=paper: repo.create(self._metadata_only(p))), "new"
            elif is_newer_revision(paper, existing):
                action, key = (lambda p=paper, row=existing: self._apply_revision(row, p)), "revised"
            else:
                continue  # already stored at this revision

            if _commit_one(session, action, f"store metadata for {arxiv_id}"):
                stats[key] += 1
            else:
                stats["failed"] += 1
        return stats

    @staticmethod
    def _apply_revision(row: Paper, paper: ArxivPaper) -> None:
        """Update a stored paper to a newer arXiv revision and queue its PDF for re-parsing.

        The old parsed text is kept (and stays searchable) until the new PDF is parsed.
        """
        row.arxiv_version = paper.version
        row.arxiv_updated_at = _parse_optional_date(paper.updated_date) or row.arxiv_updated_at
        row.title = paper.title
        row.authors = paper.authors
        row.abstract = paper.abstract
        row.categories = paper.categories
        row.pdf_url = paper.pdf_url
        row.pdf_processed = False
        row.pdf_attempts = 0
        row.pdf_failed_permanently = False
        row.pdf_last_error = None

    async def _process_backlog(
        self, rows: List[Paper], repo: PaperRepository, session: Session, quick: bool = False
    ) -> Dict[str, Any]:
        """:param quick: use the quick parser, and count download failures only if some download succeeded"""
        if not rows:
            return {"attempted": 0, "downloaded": 0, "parsed": 0, "stored": 0, "errors": []}

        rows_by_id = {row.arxiv_id: row for row in rows}
        stored = 0
        download_failures: List[tuple] = []

        def record_failure(arxiv_id: str, error: Exception) -> None:
            permanent = is_permanent_pdf_failure(error)
            row_id = rows_by_id[arxiv_id].id
            _commit_one(session, lambda: repo.record_pdf_failure(row_id, str(error), permanent), f"record PDF failure for {arxiv_id}")

        def persist(arxiv_id: str, outcome: PdfOutcome) -> None:
            """Save one paper's result as soon as it is known. Parsing takes minutes
            per PDF on CPU, so a batch interrupted part-way (task killed, container
            restarted) keeps everything parsed before the interruption."""
            nonlocal stored
            row = rows_by_id[arxiv_id]
            if isinstance(outcome, ParsedPaper):
                if _commit_one(session, lambda: self._apply_parsed_content(row, outcome), f"store PDF content for {arxiv_id}"):
                    stored += 1
            elif quick and isinstance(outcome, PDFDownloadException):
                download_failures.append((arxiv_id, outcome))
            else:
                record_failure(arxiv_id, outcome)

        results = await self._process_pdfs_batch([self._to_arxiv_paper(row) for row in rows], on_outcome=persist, quick=quick)
        if results["downloaded"]:
            for arxiv_id, error in download_failures:
                record_failure(arxiv_id, error)

        return {
            "attempted": len(rows),
            "downloaded": results["downloaded"],
            "parsed": results["parsed"],
            "stored": stored,
            "errors": results["errors"],
        }

    @staticmethod
    def _apply_parsed_content(row: Paper, parsed_paper: ParsedPaper) -> None:
        for key, value in MetadataFetcher._serialize_parsed_content(parsed_paper).items():
            setattr(row, key, value)
        row.pdf_attempts = 0
        row.pdf_last_error = None

    @staticmethod
    def _metadata_only(paper: ArxivPaper) -> PaperCreate:
        return PaperCreate(
            arxiv_id=paper.arxiv_id,
            arxiv_version=paper.version,
            arxiv_updated_at=_parse_optional_date(paper.updated_date),
            title=paper.title,
            authors=paper.authors,
            abstract=paper.abstract,
            categories=paper.categories,
            published_date=_parse_date(paper.published_date),
            pdf_url=paper.pdf_url,
            pdf_processed=False,
        )

    @staticmethod
    def _to_arxiv_paper(row: Paper) -> ArxivPaper:
        """Rebuild the arXiv API shape from a stored paper, for the download/parse pipeline."""
        return ArxivPaper(
            arxiv_id=row.arxiv_id,
            version=row.arxiv_version,
            title=row.title,
            authors=row.authors,
            abstract=row.abstract,
            categories=row.categories,
            published_date=row.published_date.isoformat(),
            updated_date=row.arxiv_updated_at.isoformat() if row.arxiv_updated_at else None,
            pdf_url=row.pdf_url,
        )

    # ------------------------------------------------------------------
    # Single-shot fetch (notebooks)
    # ------------------------------------------------------------------

    async def fetch_and_process_papers(
        self,
        max_results: Optional[int] = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        process_pdfs: bool = True,
        store_to_db: bool = True,
        db_session: Optional[Session] = None,
    ) -> Dict[str, Any]:
        """Fetch one page of papers from arXiv, process PDFs, and store to database.

        :param max_results: Maximum papers to fetch
        :param from_date: Filter papers from this date (YYYYMMDD)
        :param to_date: Filter papers to this date (YYYYMMDD)
        :param process_pdfs: Whether to download and parse PDFs
        :param store_to_db: Whether to store results in database
        :param db_session: Database session (required if store_to_db=True)
        :returns: Processing results and statistics
        """
        results = {
            "papers_fetched": 0,
            "pdfs_downloaded": 0,
            "pdfs_parsed": 0,
            "papers_stored": 0,
            "errors": [],
            "processing_time": 0,
        }
        started = time.monotonic()

        try:
            papers = await self.arxiv_client.fetch_papers(
                max_results=max_results, from_date=from_date, to_date=to_date, sort_by="submittedDate", sort_order="descending"
            )
            results["papers_fetched"] = len(papers)
            if not papers:
                logger.warning("No papers found")
                return results

            pdf_results = {}
            if process_pdfs:
                pdf_results = await self._process_pdfs_batch(papers)
                results["pdfs_downloaded"] = pdf_results["downloaded"]
                results["pdfs_parsed"] = pdf_results["parsed"]
                results["errors"].extend(pdf_results["errors"])

            if store_to_db and db_session:
                results["papers_stored"] = self._store_papers_to_db(papers, pdf_results.get("parsed_papers", {}), db_session)
            elif store_to_db:
                logger.warning("Database storage requested but no session provided")
                results["errors"].append("Database session not provided for storage")

            results["processing_time"] = time.monotonic() - started
            logger.info(
                f"Pipeline completed in {results['processing_time']:.1f}s: {results['papers_fetched']} papers, "
                f"{results['pdfs_downloaded']} PDFs, {len(results['errors'])} errors"
            )
            return results

        except Exception as e:
            logger.exception("Pipeline error")
            raise PipelineException(f"Pipeline execution failed: {e}") from e

    def _store_papers_to_db(self, papers: List[ArxivPaper], parsed_papers: Dict[str, ParsedPaper], db_session: Session) -> int:
        """Upsert papers (with parsed content where available), one transaction per paper.

        :returns: Number of papers stored successfully
        """
        paper_repo = PaperRepository(db_session)
        stored_count = 0

        for paper in papers:
            # Only fields that are actually known are set, so the upsert never
            # overwrites stored parsed content (or pdf_processed) for a paper whose
            # PDF was not parsed in this run.
            paper_data = self._metadata_only(paper).model_dump(exclude_unset=True, exclude={"pdf_processed"})
            parsed_paper = parsed_papers.get(paper.arxiv_id)
            if parsed_paper:
                paper_data.update(self._serialize_parsed_content(parsed_paper))
            paper_create = PaperCreate(**paper_data)

            if _commit_one(db_session, lambda pc=paper_create: paper_repo.upsert(pc), f"store paper {paper.arxiv_id}"):
                stored_count += 1

        logger.info(f"Stored {stored_count}/{len(papers)} papers")
        return stored_count

    # ------------------------------------------------------------------
    # PDF download + parse
    # ------------------------------------------------------------------

    async def _process_pdfs_batch(
        self, papers: List[ArxivPaper], on_outcome: Optional[Callable[[str, PdfOutcome], None]] = None, quick: bool = False
    ) -> Dict[str, Any]:
        """Download and parse PDFs concurrently.

        Downloads run concurrently (up to max_concurrent_downloads); each parse starts
        as soon as its download completes (up to max_concurrent_parsing at once).

        :param on_outcome: Called with (arxiv_id, ParsedPaper or Exception) as soon as
            each paper finishes, so callers can persist results incrementally
        :param quick: read only the PDF's text layer instead of using Docling

        :returns: {"downloaded": int, "parsed": int,
                   "parsed_papers": {arxiv_id: ParsedPaper},
                   "failures": {arxiv_id: Exception}, "errors": [str]}
        """
        download_semaphore = asyncio.Semaphore(self.max_concurrent_downloads)
        parse_semaphore = asyncio.Semaphore(self.max_concurrent_parsing)
        downloaded: set = set()

        logger.info(
            f"Processing {len(papers)} PDFs ({self.max_concurrent_downloads} concurrent downloads, "
            f"{self.max_concurrent_parsing} concurrent parses)"
        )
        async def run(paper: ArxivPaper) -> PdfOutcome:
            try:
                outcome: PdfOutcome = await self._download_and_parse(
                    paper, download_semaphore, parse_semaphore, downloaded, quick
                )
            except Exception as e:
                outcome = e
            if on_outcome:
                on_outcome(paper.arxiv_id, outcome)
            return outcome

        outcomes: List[PdfOutcome] = await asyncio.gather(*[run(paper) for paper in papers])

        parsed_papers: Dict[str, ParsedPaper] = {}
        failures: Dict[str, Exception] = {}
        for paper, outcome in zip(papers, outcomes):
            if isinstance(outcome, ParsedPaper):
                parsed_papers[paper.arxiv_id] = outcome
            else:
                failures[paper.arxiv_id] = outcome

        errors = [f"{arxiv_id}: {error}" for arxiv_id, error in failures.items()]
        logger.info(f"PDF processing: {len(downloaded)}/{len(papers)} downloaded, {len(parsed_papers)} parsed, {len(failures)} failed")
        return {
            "downloaded": len(downloaded),
            "parsed": len(parsed_papers),
            "parsed_papers": parsed_papers,
            "failures": failures,
            "errors": errors,
        }

    async def _download_and_parse(
        self,
        paper: ArxivPaper,
        download_semaphore: asyncio.Semaphore,
        parse_semaphore: asyncio.Semaphore,
        downloaded: set,
        quick: bool = False,
    ) -> ParsedPaper:
        """Download then parse one paper's PDF. Raises on failure."""
        async with download_semaphore:
            pdf_path = await self.arxiv_client.download_pdf(paper, False)
        if not pdf_path:
            raise PDFValidationError(f"No PDF available for {paper.arxiv_id}")
        downloaded.add(paper.arxiv_id)

        # Parsing happens outside the download semaphore so other downloads continue.
        async with parse_semaphore:
            if quick:
                pdf_content = await self.quick_parser.parse_pdf(pdf_path)
                # Thousands of PDFs would fill the disk; the text is what is needed.
                pdf_path.unlink(missing_ok=True)
            else:
                try:
                    pdf_content = await self.pdf_parser.parse_pdf(pdf_path)
                except (PDFTooManyPagesError, PDFTooLargeError):
                    if not self.quick_parser:
                        raise
                    pdf_content = await self.quick_parser.parse_pdf(pdf_path)

        metadata = ArxivMetadata(**paper.model_dump(exclude={"version"}))
        return ParsedPaper(arxiv_metadata=metadata, pdf_content=pdf_content)

    @staticmethod
    def _serialize_parsed_content(parsed_paper: ParsedPaper) -> Dict[str, Any]:
        """Database fields for a paper's parsed PDF content."""
        pdf_content = parsed_paper.pdf_content
        return {
            "raw_text": pdf_content.raw_text,
            "sections": [{"title": section.title, "content": section.content} for section in pdf_content.sections],
            "references": list(pdf_content.references),
            "parser_used": pdf_content.parser_used.value if pdf_content.parser_used else None,
            "parser_metadata": pdf_content.metadata or {},
            "pdf_processed": True,
            "pdf_processing_date": datetime.now(timezone.utc),
        }


def _commit_one(session: Session, action: Callable[[], Any], description: str) -> bool:
    """Run one unit of work and commit it; on any error roll back and report False.

    Keeps one failing paper from poisoning the session for the rest of a batch
    (after a failed flush, SQLAlchemy refuses further work until rollback).
    """
    try:
        action()
        session.commit()
        return True
    except Exception:
        session.rollback()
        logger.exception(f"Failed to {description}; rolled back, will retry on a later run")
        return False


def _parse_date(value: Union[str, datetime]) -> datetime:
    return date_parser.parse(value) if isinstance(value, str) else value


def _parse_optional_date(value: Optional[str]) -> Optional[datetime]:
    return _as_utc(date_parser.parse(value)) if value else None


def _as_utc(value: datetime) -> datetime:
    """Naive datetimes (e.g. read back from SQLite) are UTC."""
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def is_newer_revision(paper: ArxivPaper, row: Paper) -> bool:
    """Whether ``paper`` from the API is a later arXiv revision than the stored ``row``.

    Prefers the version suffix when both sides have one, and otherwise compares
    arXiv's <updated> date, since the API does not guarantee version suffixes in
    entry IDs. A row stored before versions were tracked counts as revised only by
    a version above 1, so re-seeing v1 does not trigger a pointless re-parse.
    """
    if paper.version is not None and row.arxiv_version is not None:
        return paper.version > row.arxiv_version

    api_updated = _parse_optional_date(paper.updated_date)
    if api_updated is not None and row.arxiv_updated_at is not None:
        return api_updated > _as_utc(row.arxiv_updated_at)

    return paper.version is not None and paper.version > 1


def make_metadata_fetcher(
    arxiv_client: ArxivClient,
    pdf_parser: PDFParserService,
    pdf_cache_dir: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> MetadataFetcher:
    """Create a MetadataFetcher configured from settings."""
    from src.config import get_settings

    settings = settings or get_settings()
    return MetadataFetcher(
        arxiv_client=arxiv_client,
        pdf_parser=pdf_parser,
        pdf_cache_dir=pdf_cache_dir,
        max_concurrent_downloads=settings.arxiv.max_concurrent_downloads,
        max_concurrent_parsing=settings.arxiv.max_concurrent_parsing,
        settings=settings,
        quick_parser=QuickPdfParser(settings.pdf_parser.quick_max_pages, settings.pdf_parser.quick_max_file_size_mb),
    )
