"""Revisions of papers submitted before the fetch window are detected and applied.

A paper's submittedDate is its v1 date, so the submission window never sees a
v2 of an older paper. Ingestion therefore also reads the recently-updated feed.
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from src.repositories.paper import PaperRepository
from src.services.arxiv import client as arxiv_module
from src.services.arxiv.client import ArxivClient

from tests.factories import api_paper, make_fetcher, sqlite_session, stored

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
    "arxiv": "http://arxiv.org/schemas/atom",
}
WINDOW_START = datetime(2026, 11, 26, 6, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 11, 30, 6, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Recently-updated feed (arXiv client)
# ---------------------------------------------------------------------------


def entry(arxiv_id: str, updated: str) -> str:
    return f"""
    <entry>
      <id>http://arxiv.org/abs/{arxiv_id}</id>
      <updated>{updated}</updated>
      <published>2025-03-01T10:00:00Z</published>
      <title>Paper {arxiv_id}</title>
      <summary>Abstract</summary>
      <author><name>Ada</name></author>
      <category term="cs.AI"/>
      <link type="application/pdf" href="http://arxiv.org/pdf/{arxiv_id}"/>
    </entry>"""


class UpdatedFeedApi:
    """Serves ``entries`` [(id, updated)] newest-updated first, in pages."""

    def __init__(self, entries, total=None):
        self.entries = entries
        self.total = len(entries) if total is None else total
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        params = {k: v[0] for k, v in parse_qs(urlparse(str(request.url)).query).items()}
        self.requests.append(params)
        start, size = int(params["start"]), int(params["max_results"])
        body = "".join(entry(i, u) for i, u in self.entries[start : start + size])
        return httpx.Response(
            200,
            text=f'<feed xmlns="{NAMESPACES["atom"]}" xmlns:opensearch="{NAMESPACES["opensearch"]}">'
            f"<opensearch:totalResults>{self.total}</opensearch:totalResults>{body}</feed>",
        )


def make_client(monkeypatch, api, page_size=2) -> ArxivClient:
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        arxiv_module.httpx, "AsyncClient", lambda *a, **kw: real_async_client(transport=httpx.MockTransport(api.handler))
    )
    settings = SimpleNamespace(
        base_url="https://export.arxiv.org/api/query",
        namespaces=NAMESPACES,
        rate_limit_delay=0,
        timeout_seconds=1,
        search_category="cs.AI",
        page_size=page_size,
        max_window_papers=100,
        pdf_cache_dir="unused",
    )
    return ArxivClient(settings)


async def test_updated_feed_stops_at_first_entry_older_than_window(monkeypatch):
    api = UpdatedFeedApi(
        [
            ("2503.00001v3", "2026-11-29T10:00:00Z"),
            ("2401.00002v2", "2026-11-28T10:00:00Z"),
            ("2411.00003v2", "2026-11-27T10:00:00Z"),
            ("2402.00004v2", "2026-11-20T10:00:00Z"),  # before the window
            ("2402.00005v2", "2026-11-19T10:00:00Z"),
        ]
    )
    client = make_client(monkeypatch, api, page_size=2)

    papers = await client.fetch_recently_updated(since=WINDOW_START)

    assert [(p.arxiv_id, p.version) for p in papers] == [("2503.00001", 3), ("2401.00002", 2), ("2411.00003", 2)]
    assert len(api.requests) == 2  # never fetched the third page
    assert api.requests[0]["search_query"] == "cat:cs.AI"
    assert (api.requests[0]["sortBy"], api.requests[0]["sortOrder"]) == ("lastUpdatedDate", "descending")


async def test_updated_feed_deduplicates_entries_shifted_between_pages(monkeypatch):
    """New announcements during paging push entries down a page; they are seen twice."""
    api = UpdatedFeedApi(
        [
            ("2503.00001v2", "2026-11-29T10:00:00Z"),
            ("2401.00002v2", "2026-11-28T10:00:00Z"),
            ("2401.00002v2", "2026-11-28T10:00:00Z"),
            ("2402.00004v2", "2026-11-01T10:00:00Z"),
        ]
    )

    papers = await make_client(monkeypatch, api).fetch_recently_updated(since=WINDOW_START)

    assert [p.arxiv_id for p in papers] == ["2503.00001", "2401.00002"]


async def test_updated_feed_accepts_naive_since(monkeypatch):
    api = UpdatedFeedApi([("2503.00001v2", "2026-11-29T10:00:00Z")])

    papers = await make_client(monkeypatch, api).fetch_recently_updated(since=datetime(2026, 11, 26))

    assert len(papers) == 1


async def test_entries_carry_their_updated_date(monkeypatch):
    api = UpdatedFeedApi([("2503.00001v2", "2026-11-29T10:00:00Z")])

    (paper,) = await make_client(monkeypatch, api).fetch_recently_updated(since=WINDOW_START)

    assert paper.updated_date == "2026-11-29T10:00:00Z"


# ---------------------------------------------------------------------------
# Applying revisions during ingestion
# ---------------------------------------------------------------------------


@pytest.fixture
def session():
    with sqlite_session() as session:
        yield session


async def ingest(session, window=(), updated=(), **kwargs):
    fetcher = make_fetcher(list(window), updated_papers=list(updated), max_pdfs_per_run=0, **kwargs)
    return fetcher, await fetcher.ingest_window(WINDOW_START, WINDOW_END, session)


def mark_all_indexed(session) -> None:
    repo = PaperRepository(session)
    for paper in stored(session).values():
        repo.mark_indexed(paper.id, paper.version)
    session.commit()


def pending_index(session) -> set[str]:
    return {p.arxiv_id for p in PaperRepository(session).get_papers_pending_index()}


async def test_revision_of_paper_submitted_before_the_window_is_applied(session):
    # Stored months ago as v1; it is outside every later submission window.
    await ingest(session, window=[api_paper("old", day=1, version=1, updated="2026-03-01T10:00:00Z")])
    mark_all_indexed(session)

    _, stats = await ingest(
        session, updated=[api_paper("old", day=1, version=2, title="Revised", updated="2026-11-28T10:00:00Z")]
    )

    paper = stored(session)["old"]
    assert (paper.arxiv_version, paper.title, paper.pdf_processed) == (2, "Revised", False)
    assert stats["papers_revised"] == 1
    assert pending_index(session) == {"old"}


async def test_unknown_old_papers_in_updated_feed_are_not_backfilled(session):
    _, stats = await ingest(session, updated=[api_paper("never-seen", day=1, version=4, updated="2026-11-28T10:00:00Z")])

    assert stored(session) == {}
    assert stats["papers_new"] == 0


async def test_revision_detected_by_updated_date_when_ids_have_no_version(session):
    """The API docs do not guarantee a version suffix in entry IDs."""
    await ingest(session, window=[api_paper("p", updated="2026-11-27T10:00:00Z")])
    mark_all_indexed(session)

    _, unchanged = await ingest(session, updated=[api_paper("p", updated="2026-11-27T10:00:00Z")])
    _, revised = await ingest(session, updated=[api_paper("p", title="Revised", updated="2026-11-29T08:00:00Z")])

    assert unchanged["papers_revised"] == 0
    assert revised["papers_revised"] == 1
    assert stored(session)["p"].title == "Revised"


async def test_v1_of_row_without_version_is_not_a_revision(session):
    """Regression: rows stored before versions were tracked were treated as
    revised whenever v1 was seen again, re-parsing their PDFs for nothing."""
    await ingest(session, window=[api_paper("legacy")])  # no version recorded
    mark_all_indexed(session)

    _, stats = await ingest(session, window=[api_paper("legacy", version=1)])

    assert stats["papers_revised"] == 0
    assert pending_index(session) == set()


async def test_paper_in_both_feeds_is_stored_at_its_latest_revision(session):
    _, stats = await ingest(
        session,
        window=[api_paper("fresh", version=1, updated="2026-11-27T10:00:00Z")],
        updated=[api_paper("fresh", version=2, updated="2026-11-29T10:00:00Z")],
    )

    assert stats["papers_new"] == 1
    assert stored(session)["fresh"].arxiv_version == 2


async def test_revision_scan_can_be_disabled(session):
    fetcher, _ = await ingest(session, window=[api_paper("p")], fetch_revisions=False)

    fetcher.arxiv_client.fetch_recently_updated.assert_not_awaited()
