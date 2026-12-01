import asyncio
import logging
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import httpx
from dateutil import parser as date_parser
from src.config import ArxivSettings
from src.exceptions import ArxivAPIException, ArxivAPITimeoutError, ArxivParseError, PDFDownloadException, PDFDownloadTimeoutError
from src.schemas.arxiv.paper import ArxivPaper
from src.utils.arxiv_ids import split_version, strip_version

logger = logging.getLogger(__name__)

_MAX_EMPTY_PAGE_RETRIES = 2
_API_MAX_RESULTS = 30_000  # the API rejects start/max_results beyond this


def _as_utc(value: datetime) -> datetime:
    """Treat naive datetimes as UTC so they compare with API timestamps."""
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _parse_api_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return _as_utc(date_parser.isoparse(value))
    except ValueError:
        return None


class ArxivClient:
    """Client for fetching papers from arXiv API."""

    def __init__(self, settings: ArxivSettings):
        self._settings = settings
        self._last_request_time: Optional[float] = None
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None

    @cached_property
    def pdf_cache_dir(self) -> Path:
        """PDF cache directory."""
        cache_dir = Path(self._settings.pdf_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    @property
    def base_url(self) -> str:
        return self._settings.base_url

    @property
    def namespaces(self) -> dict:
        return self._settings.namespaces

    @property
    def rate_limit_delay(self) -> float:
        return self._settings.rate_limit_delay

    @property
    def timeout_seconds(self) -> int:
        return self._settings.timeout_seconds

    @property
    def max_results(self) -> int:
        return self._settings.max_results

    @property
    def search_category(self) -> str:
        return self._settings.search_category

    async def fetch_papers(
        self,
        max_results: Optional[int] = None,
        start: int = 0,
        sort_by: str = "submittedDate",
        sort_order: str = "descending",
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> List[ArxivPaper]:
        """
        Fetch papers from arXiv for the configured category.

        Args:
            max_results: Maximum number of papers to fetch (uses settings default if None)
            start: Starting index for pagination
            sort_by: Sort criteria (submittedDate, lastUpdatedDate, relevance)
            sort_order: Sort order (ascending, descending)
            from_date: Filter papers submitted after this date (format: YYYYMMDD)
            to_date: Filter papers submitted before this date (format: YYYYMMDD)

        Returns:
            List of ArxivPaper objects for the configured category
        """
        if max_results is None:
            max_results = self.max_results

        # Build search query
        search_query = f"cat:{self.search_category}"

        # Add date filtering if provided
        if from_date or to_date:
            # Convert dates to arXiv format (YYYYMMDDHHMM) - use 0000 for start of day, 2359 for end
            date_from = f"{from_date}0000" if from_date else "*"
            date_to = f"{to_date}2359" if to_date else "*"
            # Use correct arXiv API syntax with + symbols
            search_query += f" AND submittedDate:[{date_from}+TO+{date_to}]"

        params = {
            "search_query": search_query,
            "start": start,
            "max_results": min(max_results, 2000),
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }

        logger.info(f"Fetching {max_results} {self.search_category} papers from arXiv")
        xml_data = await self._rate_limited_get(f"{self.base_url}?{urlencode(params, quote_via=quote, safe=':+[]')}")
        papers = self._parse_response(xml_data)
        logger.info(f"Fetched {len(papers)} papers")
        return papers

    async def fetch_papers_with_query(
        self,
        search_query: str,
        max_results: Optional[int] = None,
        start: int = 0,
        sort_by: str = "submittedDate",
        sort_order: str = "descending",
    ) -> List[ArxivPaper]:
        """
        Fetch papers from arXiv using a custom search query.

        Args:
            search_query: Custom arXiv search query (e.g., "cat:cs.AI AND submittedDate:[20240101 TO 20241231]")
            max_results: Maximum number of papers to fetch (uses settings default if None)
            start: Starting index for pagination
            sort_by: Sort criteria (submittedDate, lastUpdatedDate, relevance)
            sort_order: Sort order (ascending, descending)

        Returns:
            List of ArxivPaper objects matching the search query

        Examples:
            # Papers from last 30 days
            "cat:cs.AI AND submittedDate:[20240101 TO *]"

            # Papers by specific author
            "au:LeCun AND cat:cs.AI"

            # Papers with specific keywords in title
            "ti:transformer AND cat:cs.AI"
        """
        if max_results is None:
            max_results = self.max_results

        params = {
            "search_query": search_query,
            "start": start,
            "max_results": min(max_results, 2000),
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }

        xml_data = await self._rate_limited_get(f"{self.base_url}?{urlencode(params, quote_via=quote, safe=':+[]*')}")
        papers = self._parse_response(xml_data)
        logger.info(f"Query returned {len(papers)} papers")
        return papers

    async def fetch_papers_in_window(
        self,
        from_dt: datetime,
        to_dt: datetime,
        page_size: Optional[int] = None,
        max_papers: Optional[int] = None,
    ) -> Tuple[List[ArxivPaper], int]:
        """Fetch every paper in the configured category submitted within a time window.

        Pages through the results until the API's ``totalResults`` is reached, rather
        than stopping after one page. Results are sorted by submission date ascending
        so that pages are stable while paging.

        :param from_dt: Window start (UTC)
        :param to_dt: Window end (UTC)
        :param page_size: Results per request (defaults to settings.page_size)
        :param max_papers: Safety cap on papers returned (defaults to settings.max_window_papers)
        :returns: (unique papers fetched, total reported by the API)
        """
        max_papers = max_papers or self._settings.max_window_papers
        search_query = (
            f"cat:{self.search_category} AND "
            f"submittedDate:[{from_dt.strftime('%Y%m%d%H%M')}+TO+{to_dt.strftime('%Y%m%d%H%M')}]"
        )

        papers: Dict[str, ArxivPaper] = {}
        total = 0
        async for page, total in self._iter_pages(search_query, "submittedDate", "ascending", page_size):
            for paper in page:
                papers.setdefault(paper.arxiv_id, paper)
            if len(papers) >= max_papers and len(papers) < total:
                logger.warning(
                    f"Stopped after {len(papers)} papers (cap {max_papers}) of {total} in window "
                    f"{from_dt:%Y-%m-%d %H:%M} to {to_dt:%Y-%m-%d %H:%M}; the rest are not ingested this run"
                )
                break

        if len(papers) < total:
            logger.warning(f"Fetched {len(papers)} of {total} papers reported by arXiv for the window")
        else:
            logger.info(f"Fetched all {total} papers in window {from_dt:%Y-%m-%d %H:%M} to {to_dt:%Y-%m-%d %H:%M}")

        return list(papers.values()), total

    async def fetch_recently_updated(
        self,
        since: datetime,
        page_size: Optional[int] = None,
        max_papers: Optional[int] = None,
    ) -> List[ArxivPaper]:
        """Papers in the category whose latest version was submitted at or after ``since``.

        Catches revisions of papers submitted long ago, which a submittedDate window
        never sees (submittedDate is the v1 date). The API has no last-updated
        filter, only a sort order, so this pages newest-updated first and stops at
        the first entry older than ``since``. Updates announced while paging push
        entries further down, so they may be seen twice (deduplicated), never skipped.

        :returns: Papers updated since ``since``, newest first (deduplicated)
        """
        max_papers = max_papers or self._settings.max_window_papers
        since = _as_utc(since)
        papers: Dict[str, ArxivPaper] = {}

        async for page, _ in self._iter_pages(f"cat:{self.search_category}", "lastUpdatedDate", "descending", page_size):
            reached_older = False
            for paper in page:
                updated = _parse_api_date(paper.updated_date)
                if updated is None or updated < since:
                    reached_older = True
                    break
                papers.setdefault(paper.arxiv_id, paper)
            if reached_older:
                break
            if len(papers) >= max_papers:
                logger.warning(f"Stopped after {len(papers)} recently updated papers (cap {max_papers}); older updates not checked")
                break

        logger.info(f"{len(papers)} {self.search_category} papers updated since {since:%Y-%m-%d %H:%M} UTC")
        return list(papers.values())

    async def _iter_pages(
        self, search_query: str, sort_by: str, sort_order: str, page_size: Optional[int] = None
    ) -> AsyncIterator[Tuple[List[ArxivPaper], int]]:
        """Yield ``(page, total)`` for a query until ``totalResults`` is reached.

        The arXiv API intermittently returns an empty page before the end of the
        results; such pages are retried before concluding the results are exhausted.
        Stops at the API's limit of 30,000 results per query.
        """
        page_size = min(page_size or self._settings.page_size, 2000)
        start = 0
        empty_page_retries = 0

        while start < _API_MAX_RESULTS:
            params = {"search_query": search_query, "start": start, "max_results": page_size, "sortBy": sort_by, "sortOrder": sort_order}
            xml_data = await self._rate_limited_get(f"{self.base_url}?{urlencode(params, quote_via=quote, safe=':+[]')}")
            page = self._parse_response(xml_data)
            total = self._parse_total_results(xml_data)

            if not page:
                if start < total and empty_page_retries < _MAX_EMPTY_PAGE_RETRIES:
                    empty_page_retries += 1
                    logger.warning(f"Empty arXiv page at start={start} of {total}; retrying")
                    continue
                # Still report the total, so callers can log a shortfall.
                yield [], total
                return

            empty_page_retries = 0
            yield page, total
            start += len(page)
            if start >= total:
                return

    async def _throttle(self) -> None:
        """Wait until at least ``rate_limit_delay`` has passed since the previous
        request to arXiv (API or PDF), across all concurrent tasks.

        arXiv asks for no more than one request every 3 seconds. The lock makes
        concurrent callers (e.g. parallel PDF downloads) take turns instead of all
        sleeping the same delay and then firing at once.
        """
        async with self._rate_lock():
            if self._last_request_time is not None:
                wait = self.rate_limit_delay - (time.monotonic() - self._last_request_time)
                if wait > 0:
                    await asyncio.sleep(wait)
            self._last_request_time = time.monotonic()

    def _rate_lock(self) -> asyncio.Lock:
        # asyncio locks belong to one event loop; Airflow tasks may reuse this client
        # across separate asyncio.run() calls, so keep one lock per loop.
        loop = asyncio.get_running_loop()
        if self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock

    async def _rate_limited_get(self, url: str) -> str:
        """GET ``url`` respecting the arXiv rate limit, mapping errors to arXiv exceptions."""
        await self._throttle()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.get(url)
                response.raise_for_status()
                return response.text
        except httpx.TimeoutException as e:
            raise ArxivAPITimeoutError(f"arXiv API request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise ArxivAPIException(f"arXiv API returned error {e.response.status_code}: {e}") from e
        except httpx.HTTPError as e:
            raise ArxivAPIException(f"arXiv API request failed: {e}") from e

    def _parse_total_results(self, xml_data: str) -> int:
        """Read ``opensearch:totalResults`` from an arXiv API response (0 if absent)."""
        try:
            elem = ET.fromstring(xml_data).find("opensearch:totalResults", self.namespaces)
            return int(elem.text) if elem is not None and elem.text else 0
        except (ET.ParseError, ValueError) as e:
            raise ArxivParseError(f"Failed to read totalResults from arXiv response: {e}") from e

    async def fetch_paper_by_id(self, arxiv_id: str) -> Optional[ArxivPaper]:
        """
        Fetch a specific paper by its arXiv ID.

        Args:
            arxiv_id: arXiv paper ID (e.g., "2507.17748v1" or "2507.17748")

        Returns:
            ArxivPaper object or None if not found
        """
        # Clean the arXiv ID (remove version if needed for search)
        clean_id = strip_version(arxiv_id)
        params = {"id_list": clean_id, "max_results": 1}

        xml_data = await self._rate_limited_get(f"{self.base_url}?{urlencode(params, quote_via=quote, safe=':+[]*')}")
        papers = self._parse_response(xml_data)
        if not papers:
            logger.warning(f"Paper {arxiv_id} not found")
            return None
        return papers[0]

    def _parse_response(self, xml_data: str) -> List[ArxivPaper]:
        """
        Parse arXiv API XML response into ArxivPaper objects.

        Args:
            xml_data: Raw XML response from arXiv API

        Returns:
            List of parsed ArxivPaper objects
        """
        try:
            root = ET.fromstring(xml_data)
            entries = root.findall("atom:entry", self.namespaces)

            papers = []
            for entry in entries:
                paper = self._parse_single_entry(entry)
                if paper:
                    papers.append(paper)

            return papers

        except ET.ParseError as e:
            logger.exception(f"Failed to parse arXiv XML response: {e}")
            raise ArxivParseError(f"Failed to parse arXiv XML response: {e}")
        except Exception as e:
            logger.exception(f"Unexpected error parsing arXiv response: {e}")
            raise ArxivParseError(f"Unexpected error parsing arXiv response: {e}")

    def _parse_single_entry(self, entry: ET.Element) -> Optional[ArxivPaper]:
        """
        Parse a single entry from arXiv XML response.

        Args:
            entry: XML entry element

        Returns:
            ArxivPaper object or None if parsing fails
        """
        try:
            # Extract basic metadata
            versioned_id = self._get_arxiv_id(entry)
            if not versioned_id:
                return None
            arxiv_id, version = split_version(versioned_id)

            title = self._get_text(entry, "atom:title", clean_newlines=True)
            authors = self._get_authors(entry)
            abstract = self._get_text(entry, "atom:summary", clean_newlines=True)
            published = self._get_text(entry, "atom:published")
            updated = self._get_text(entry, "atom:updated")
            categories = self._get_categories(entry)
            pdf_url = self._get_pdf_url(entry)

            return ArxivPaper(
                arxiv_id=arxiv_id,
                version=version,
                title=title,
                authors=authors,
                abstract=abstract,
                published_date=published,
                updated_date=updated or None,
                categories=categories,
                pdf_url=pdf_url,
            )

        except Exception as e:
            logger.exception(f"Failed to parse entry: {e}")
            return None

    def _get_text(self, element: ET.Element, path: str, clean_newlines: bool = False) -> str:
        """
        Extract text from XML element safely.

        Args:
            element: Parent XML element
            path: XPath to find the text element
            clean_newlines: Whether to replace newlines with spaces

        Returns:
            Extracted text or empty string
        """
        elem = element.find(path, self.namespaces)
        if elem is None or elem.text is None:
            return ""

        text = elem.text.strip()
        return text.replace("\n", " ") if clean_newlines else text

    def _get_arxiv_id(self, entry: ET.Element) -> Optional[str]:
        """
        Extract arXiv ID from entry.

        Args:
            entry: XML entry element

        Returns:
            arXiv ID or None
        """
        id_elem = entry.find("atom:id", self.namespaces)
        if id_elem is None or id_elem.text is None:
            return None
        return id_elem.text.split("/")[-1]

    def _get_authors(self, entry: ET.Element) -> List[str]:
        """
        Extract author names from entry.

        Args:
            entry: XML entry element

        Returns:
            List of author names
        """
        authors = []
        for author in entry.findall("atom:author", self.namespaces):
            name = self._get_text(author, "atom:name")
            if name:
                authors.append(name)
        return authors

    def _get_categories(self, entry: ET.Element) -> List[str]:
        """
        Extract categories from entry.

        Args:
            entry: XML entry element

        Returns:
            List of category terms
        """
        categories = []
        for category in entry.findall("atom:category", self.namespaces):
            term = category.get("term")
            if term:
                categories.append(term)
        return categories

    def _get_pdf_url(self, entry: ET.Element) -> str:
        """
        Extract PDF URL from entry links.

        Args:
            entry: XML entry element

        Returns:
            PDF URL or empty string (always HTTPS)
        """
        for link in entry.findall("atom:link", self.namespaces):
            if link.get("type") == "application/pdf":
                url = link.get("href", "")
                # Convert HTTP to HTTPS for arXiv URLs
                if url.startswith("http://arxiv.org/"):
                    url = url.replace("http://arxiv.org/", "https://arxiv.org/")
                return url
        return ""

    async def download_pdf(self, paper: ArxivPaper, force_download: bool = False) -> Optional[Path]:
        """
        Download PDF for a given paper to local cache.

        Args:
            paper: ArxivPaper object containing PDF URL
            force_download: Force re-download even if file exists

        Returns:
            Path to downloaded PDF file or None if download failed
        """
        if not paper.pdf_url:
            logger.error(f"No PDF URL for paper {paper.arxiv_id}")
            return None

        pdf_path = self._get_pdf_path(paper.arxiv_id, paper.version)

        # Return cached PDF if exists
        if pdf_path.exists() and not force_download:
            logger.info(f"Using cached PDF: {pdf_path.name}")
            return pdf_path

        # Download with retry
        if await self._download_with_retry(paper.pdf_url, pdf_path):
            return pdf_path
        else:
            return None

    def _get_pdf_path(self, arxiv_id: str, version: Optional[int] = None) -> Path:
        """Local cache path for a paper's PDF.

        The revision is part of the file name, so a new revision is downloaded
        instead of being served the previous revision's cached PDF.
        """
        name = f"{arxiv_id}v{version}" if version else arxiv_id
        safe_filename = name.replace("/", "_") + ".pdf"
        return self.pdf_cache_dir / safe_filename

    async def _download_with_retry(self, url: str, path: Path, max_retries: Optional[int] = None) -> bool:
        """Download a file with retry logic.

        The body is streamed into a temporary ``.part`` file next to ``path`` and only
        renamed into place once the download completes. ``os.replace`` is atomic on the
        same filesystem, so ``path`` either does not exist or holds a complete file:
        an interrupted or failed download can never leave a truncated PDF that later
        runs would treat as a valid cache hit. The temporary file is always removed.
        """
        if max_retries is None:
            max_retries = self._settings.download_max_retries

        logger.info(f"Downloading PDF from {url}")

        tmp_path = path.with_name(path.name + ".part")
        try:
            return await self._download_attempts(url, path, tmp_path, max_retries)
        finally:
            tmp_path.unlink(missing_ok=True)

    async def _download_attempts(self, url: str, path: Path, tmp_path: Path, max_retries: int) -> bool:
        """Run download attempts into ``tmp_path``, promoting it to ``path`` on success."""
        for attempt in range(max_retries):
            await self._throttle()  # every attempt, including retries, respects the rate limit
            try:
                async with httpx.AsyncClient(timeout=float(self.timeout_seconds)) as client:
                    async with client.stream("GET", url) as response:
                        response.raise_for_status()
                        with open(tmp_path, "wb") as f:
                            async for chunk in response.aiter_bytes():
                                f.write(chunk)
                os.replace(tmp_path, path)
                logger.info(f"Successfully downloaded to {path.name}")
                return True

            except httpx.TimeoutException as e:
                if attempt < max_retries - 1:
                    wait_time = self._settings.download_retry_delay_base * (attempt + 1)
                    logger.warning(f"PDF download timeout (attempt {attempt + 1}/{max_retries}): {e}")
                    logger.info(f"Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                else:
                    logger.exception(f"PDF download failed after {max_retries} attempts due to timeout: {e}")
                    raise PDFDownloadTimeoutError(f"PDF download timed out after {max_retries} attempts: {e}")
            except httpx.HTTPError as e:
                if attempt < max_retries - 1:
                    wait_time = self._settings.download_retry_delay_base * (attempt + 1)  # Exponential backoff
                    logger.warning(f"Download failed (attempt {attempt + 1}/{max_retries}): {e}")
                    logger.info(f"Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                else:
                    logger.exception(f"Failed after {max_retries} attempts: {e}")
                    raise PDFDownloadException(f"PDF download failed after {max_retries} attempts: {e}")
            except Exception as e:
                logger.exception(f"Unexpected download error: {e}")
                raise PDFDownloadException(f"Unexpected error during PDF download: {e}")

        # Only reached when max_retries < 1 (no attempt made).
        return False
