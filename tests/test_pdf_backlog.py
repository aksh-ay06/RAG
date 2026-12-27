"""The hourly job that reads the PDFs the daily run has no time for."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from src.exceptions import PDFDownloadException, PDFParsingException, PDFTooManyPagesError, PDFValidationError
from src.schemas.pdf_parser.models import ParserType, PdfContent
from src.services.pdf_parser.quick import QuickPdfParser, is_heading, split_sections

from tests.factories import api_paper, make_fetcher, sqlite_session, stored

FROM = datetime(2026, 11, 26, tzinfo=timezone.utc)
TO = datetime(2026, 11, 30, tzinfo=timezone.utc)


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


def write_pdf(path: Path, pages: list) -> Path:
    """A minimal real PDF with one text line per entry."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        text = "BT /F1 10 Tf 12 TL 40 780 Td " + " ".join(f"({line}) Tj T*" for line in lines) + " ET"
        objects.append(f"<< /Length {len(text)} >>\nstream\n{text}\nendstream")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents {len(objects)} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    body, offsets = "%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    xref = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    trailer = f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF"
    path.write_bytes(f"{body}xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{xref}{trailer}".encode("latin-1"))
    return path


BODY = ["The model reads every line of this page and keeps the words."] * 8


# --- Quick parser -----------------------------------------------------------------------


async def test_quick_parser_reads_text_and_sections(tmp_path):
    pdf = write_pdf(tmp_path / "p.pdf", [["1 Introduction", *BODY], ["2.1 Data sets", *BODY]])

    content = await QuickPdfParser(10, 5).parse_pdf(pdf)

    assert [s.title for s in content.sections] == ["1 Introduction", "2.1 Data sets"]
    assert content.raw_text.count("keeps the words") == 16
    assert content.parser_used == ParserType.QUICK


@pytest.mark.parametrize(
    "pages, limit, error",
    [([BODY, BODY], 1, PDFTooManyPagesError), ([["x"]], 5, PDFParsingException)],
    ids=["too many pages", "scanned"],
)
async def test_quick_parser_rejects_what_it_cannot_read(tmp_path, pages, limit, error):
    with pytest.raises(error):
        await QuickPdfParser(limit, 5).parse_pdf(write_pdf(tmp_path / "p.pdf", pages))


async def test_quick_parser_rejects_a_file_that_is_not_a_pdf(tmp_path):
    (tmp_path / "p.pdf").write_text("<html>Not found</html>")
    with pytest.raises(PDFValidationError):
        await QuickPdfParser(5, 5).parse_pdf(tmp_path / "p.pdf")


@pytest.mark.parametrize("line", ["1 Introduction", "3.2 Training details", "IV. RESULTS", "References", "A Proofs for Lemmas"])
def test_headings(line):
    assert is_heading(line)


@pytest.mark.parametrize("line", ["12 34.5 67.8", "3 models were trained.", "2 x = y + 1", "the introduction", "5 epochs", ""])
def test_not_headings(line):
    assert not is_heading(line)


def test_no_text_is_lost_between_sections():
    text = "front matter\n1 Introduction\na\nb\nReferences\nc"
    assert [(s.title, s.content) for s in split_sections(text)] == [
        ("Content", "front matter"),
        ("1 Introduction", "a\nb"),
        ("References", "c"),
    ]


# --- Draining ---------------------------------------------------------------------------


async def fetcher_with_backlog(session, count, failures=None):
    fetcher = make_fetcher([api_paper(f"p{i}") for i in range(count)], max_pdfs_per_run=0)
    await fetcher.ingest_window(FROM, TO, session)
    del fetcher._process_pdfs_batch  # the real batch, with fake downloads and parsing
    failures = failures or {}
    fetcher.downloads = []

    async def download_pdf(paper, force):
        fetcher.downloads.append(paper.arxiv_id)
        if isinstance(failures.get(paper.arxiv_id), PDFDownloadException):
            raise failures[paper.arxiv_id]
        return SimpleNamespace(name=paper.arxiv_id, unlink=lambda missing_ok: None)

    async def parse_pdf(path):
        if path.name in failures:
            raise failures[path.name]
        return PdfContent(raw_text=f"Text of {path.name}", parser_used=ParserType.QUICK)

    fetcher.arxiv_client.download_pdf = download_pdf
    fetcher.quick_parser = SimpleNamespace(parse_pdf=parse_pdf)
    return fetcher


async def test_backlog_is_read_in_batches_until_empty(session):
    fetcher = await fetcher_with_backlog(session, 7)

    stats = await fetcher.drain_pdf_backlog(session, max_seconds=60, batch_size=3)

    assert (stats["stored"], stats["arxiv_unavailable"]) == (7, False)
    assert {p.parser_used for p in stored(session).values()} == {"quick"}
    assert len(fetcher.downloads) == 7


async def test_a_paper_that_fails_is_tried_once_per_run_and_counted(session):
    fetcher = await fetcher_with_backlog(session, 4, {"p1": PDFParsingException("bad"), "p2": PDFDownloadException("404")})

    stats = await fetcher.drain_pdf_backlog(session, max_seconds=60, batch_size=4)

    assert stats["stored"] == 2 and sorted(fetcher.downloads) == ["p0", "p1", "p2", "p3"]
    assert {k: p.pdf_attempts for k, p in stored(session).items()} == {"p0": 0, "p1": 1, "p2": 1, "p3": 0}


async def test_an_arxiv_outage_stops_the_run_without_using_up_attempts(session):
    failures = {f"p{i}": PDFDownloadException("down") for i in range(6)}
    fetcher = await fetcher_with_backlog(session, 6, failures)

    stats = await fetcher.drain_pdf_backlog(session, max_seconds=60, batch_size=3)

    assert stats["arxiv_unavailable"] and len(fetcher.downloads) == 3
    assert {p.pdf_attempts for p in stored(session).values()} == {0}


async def test_no_new_batch_starts_after_the_time_limit(session):
    fetcher = await fetcher_with_backlog(session, 4)

    assert (await fetcher.drain_pdf_backlog(session, max_seconds=0))["attempted"] == 0


async def test_downloaded_pdfs_are_deleted_once_read(session, tmp_path):
    fetcher = await fetcher_with_backlog(session, 1)
    pdf = write_pdf(tmp_path / "p0.pdf", [BODY])

    async def download_pdf(paper, force):
        return pdf

    fetcher.arxiv_client.download_pdf = download_pdf
    fetcher.quick_parser = QuickPdfParser(5, 5)

    assert (await fetcher.drain_pdf_backlog(session, max_seconds=60))["stored"] == 1
    assert not pdf.exists()


async def test_papers_over_the_docling_limits_get_the_quick_parser(session):
    fetcher = await fetcher_with_backlog(session, 1)

    async def too_long(path):
        raise PDFTooManyPagesError("40 > 30")

    fetcher.pdf_parser.parse_pdf = too_long
    fetcher.settings.arxiv.max_pdfs_per_run = 10
    await fetcher.ingest_window(FROM, TO, session)

    assert stored(session)["p0"].parser_used == "quick"


# --- Airflow ----------------------------------------------------------------------------


def test_every_pool_the_dags_use_is_created():
    """A task whose pool does not exist waits forever."""
    import re

    airflow = Path(__file__).resolve().parent.parent / "airflow"
    used = {pool for dag in (airflow / "dags").glob("*.py") for pool in re.findall(r'pool="(\w+)"', dag.read_text())}
    created = set(re.findall(r"airflow pools set (\w+)", (airflow / "entrypoint.sh").read_text()))
    assert used == created
