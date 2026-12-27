"""Shared test builders for ingestion tests (SQLite + fake arXiv API and PDF pipeline)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import src.models.paper  # noqa: F401
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from src.db.interfaces.postgresql import Base
from src.models.paper import Paper
from src.schemas.arxiv.paper import ArxivPaper
from src.schemas.pdf_parser.models import ArxivMetadata, ParsedPaper, ParserType, PdfContent
from src.services.metadata_fetcher import MetadataFetcher


def sqlite_session() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)()


def api_paper(
    arxiv_id: str,
    day: int = 27,
    version: Optional[int] = None,
    title: Optional[str] = None,
    updated: Optional[str] = None,
) -> ArxivPaper:
    """A paper as the arXiv API returns it. ``day`` is the v1 submission day in
    November 2026; ``updated`` is the ISO date of the latest revision."""
    return ArxivPaper(
        arxiv_id=arxiv_id,
        version=version,
        title=title or f"Paper {arxiv_id}",
        authors=["Ada"],
        abstract="Abstract",
        categories=["cs.AI"],
        published_date=f"2026-11-{day:02d}T10:00:00Z",
        updated_date=updated,
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


def parsed(paper: ArxivPaper) -> ParsedPaper:
    return ParsedPaper(
        arxiv_metadata=ArxivMetadata(**paper.model_dump(exclude={"version"})),
        pdf_content=PdfContent(raw_text=f"Full text of {paper.arxiv_id}", parser_used=ParserType.DOCLING),
    )


def make_fetcher(
    window_papers: List[ArxivPaper],
    failures: Optional[Dict[str, Exception]] = None,
    max_pdfs_per_run: int = 10,
    max_pdf_attempts: int = 3,
    updated_papers: Optional[List[ArxivPaper]] = None,
    fetch_revisions: bool = True,
) -> MetadataFetcher:
    """MetadataFetcher whose arXiv API returns ``window_papers`` for the submission
    window and ``updated_papers`` for the recently-updated feed, and whose PDF
    pipeline parses every paper except those in ``failures`` (which fail with the
    given exception)."""
    failures = failures or {}
    arxiv_client = MagicMock()
    arxiv_client.fetch_papers_in_window = AsyncMock(return_value=(window_papers, len(window_papers)))
    arxiv_client.fetch_recently_updated = AsyncMock(return_value=updated_papers or [])
    fetcher = MetadataFetcher(
        arxiv_client=arxiv_client,
        pdf_parser=MagicMock(),
        pdf_cache_dir=Path("unused"),
        settings=SimpleNamespace(
            arxiv=SimpleNamespace(
                max_pdfs_per_run=max_pdfs_per_run, max_pdf_attempts=max_pdf_attempts, fetch_revisions=fetch_revisions
            )
        ),
    )

    async def process(papers, on_outcome=None, quick=False):
        ok = {p.arxiv_id: parsed(p) for p in papers if p.arxiv_id not in failures}
        failed = {p.arxiv_id: failures[p.arxiv_id] for p in papers if p.arxiv_id in failures}
        if on_outcome:
            for arxiv_id, outcome in {**ok, **failed}.items():
                on_outcome(arxiv_id, outcome)
        return {"downloaded": len(papers), "parsed": len(ok), "parsed_papers": ok, "failures": failed, "errors": []}

    fetcher._process_pdfs_batch = AsyncMock(side_effect=process)
    return fetcher


def stored(session: Session) -> Dict[str, Paper]:
    session.expire_all()
    return {p.arxiv_id: p for p in session.query(Paper).all()}


def with_llm_limits(ollama):
    """Give a fake Ollama client the real one's limits: room for any prompt, never busy."""
    ollama.generation_options = {}
    ollama.prompt_token_budget = 100_000
    ollama.default_model = "llama3.2:1b"
    ollama.allowed_models = ["llama3.2:1b"]
    ollama.ensure_capacity = lambda: None
    return ollama
