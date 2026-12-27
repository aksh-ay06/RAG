"""Fast PDF text extraction, for working through a large backlog.

Reads the text stored in the PDF instead of analysing page images as Docling does. That
takes well under a second per paper, at the cost of rougher structure: headings are found
by their numbering, and tables and formulas come out as loose text.
"""

import asyncio
import re
import threading
from pathlib import Path
from typing import List

import pypdfium2 as pdfium
from src.exceptions import PDFParsingException, PDFTooLargeError, PDFTooManyPagesError, PDFValidationError
from src.schemas.pdf_parser.models import PaperSection, ParserType, PdfContent

# PDFium is not thread-safe.
_PDFIUM_LOCK = threading.Lock()

# "3 Method", "3.1. Data sets", "IV. RESULTS", "A Proofs", or a well-known unnumbered heading.
_HEADING = re.compile(
    r"(?:(?:\d{1,2}(?:\.\d{1,2}){0,2}|[IVX]{1,5}|[A-H])\.?\s+[A-Z][^.!?=]{2,70}"
    r"|abstract|introduction|related work|conclusions?|discussion|acknowledge?ments?|references|bibliography|appendix)",
    re.IGNORECASE,
)
_HYPHENATED = re.compile(r"(?<=[a-z])[-\u00ad\u0002\ufffe]\r?\n?(?=[a-z])")
# Fewer characters per page than this means the pages are scanned images.
MIN_CHARS_PER_PAGE = 200


def is_heading(line: str) -> bool:
    if not _HEADING.fullmatch(line) or len(line.split()) > 10:
        return False
    title = re.sub(r"^[\dIVX.]+\s+|^[A-H]\.?\s+", "", line)
    return title[:1].isupper() and sum(c.isalpha() or c.isspace() for c in title) / len(title) > 0.85


def split_sections(text: str) -> List[PaperSection]:
    sections, title, lines = [], "Content", []
    for line in [*(line.strip() for line in text.splitlines()), None]:
        if line is None or is_heading(line):
            content = "\n".join(lines).strip()
            if content:
                sections.append(PaperSection(title=title, content=content))
            title, lines = line, []
        elif line:
            lines.append(line)
    return sections


class QuickPdfParser:
    """Same interface as ``PDFParserService``."""

    def __init__(self, max_pages: int, max_file_size_mb: int):
        self.max_pages = max_pages
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

    async def parse_pdf(self, pdf_path: Path) -> PdfContent:
        """:raises PDFValidationError: the PDF is unusable or over limits (permanent)
        :raises PDFParsingException: it has no readable text, so it needs Docling
        """
        return await asyncio.to_thread(self._parse, pdf_path)

    def _parse(self, pdf_path: Path) -> PdfContent:
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise PDFValidationError(f"PDF file is missing or empty: {pdf_path}")
        if pdf_path.stat().st_size > self.max_file_size_bytes:
            raise PDFTooLargeError(f"PDF file is too large: {pdf_path}")

        with _PDFIUM_LOCK:
            try:
                document = pdfium.PdfDocument(str(pdf_path))
            except pdfium.PdfiumError as e:
                raise PDFValidationError(f"Not a readable PDF: {pdf_path}: {e}") from e
            try:
                pages = len(document)
                if pages > self.max_pages:
                    raise PDFTooManyPagesError(f"PDF has too many pages: {pages} > {self.max_pages}")
                texts = []
                for number in range(pages):
                    page = document[number]
                    text_page = page.get_textpage()
                    texts.append(text_page.get_text_bounded())
                    text_page.close()
                    page.close()
            except pdfium.PdfiumError as e:
                raise PDFParsingException(f"Failed to read {pdf_path}: {e}") from e
            finally:
                document.close()

        # PostgreSQL cannot store NUL characters.
        text = _HYPHENATED.sub("", "\n".join(texts)).replace("\x00", "")
        if len(text) < MIN_CHARS_PER_PAGE * pages:
            raise PDFParsingException(f"No readable text layer (scanned?): {pdf_path}")
        return PdfContent(
            sections=split_sections(text),
            raw_text=text,
            parser_used=ParserType.QUICK,
            metadata={"source": "pdfium text layer"},
        )
