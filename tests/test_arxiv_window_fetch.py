"""Window fetches must page through every result the arXiv API reports."""

from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from src.services.arxiv import client as arxiv_module
from src.services.arxiv.client import ArxivClient

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
    "arxiv": "http://arxiv.org/schemas/atom",
}
FROM = datetime(2026, 11, 20, 6, 0, tzinfo=timezone.utc)
TO = datetime(2026, 11, 30, 6, 0, tzinfo=timezone.utc)


def entry(arxiv_id: str) -> str:
    return f"""
    <entry>
      <id>http://arxiv.org/abs/{arxiv_id}</id>
      <title>Paper {arxiv_id}</title>
      <summary>Abstract</summary>
      <published>2026-11-25T10:00:00Z</published>
      <author><name>Ada</name></author>
      <category term="cs.AI"/>
      <link type="application/pdf" href="http://arxiv.org/pdf/{arxiv_id}"/>
    </entry>"""


def feed(ids: list[str], total: int) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="{NAMESPACES['atom']}" xmlns:opensearch="{NAMESPACES['opensearch']}">
      <opensearch:totalResults>{total}</opensearch:totalResults>
      {''.join(entry(i) for i in ids)}
    </feed>"""


class FakeArxivApi:
    """Serves ``ids`` in pages. ``empty_once_at`` makes one request at that offset come
    back empty, imitating the real API's intermittent empty pages."""

    def __init__(self, ids: list[str], total: int | None = None, empty_once_at: int | None = None):
        self.ids = ids
        self.total = len(ids) if total is None else total
        self.empty_once_at = empty_once_at
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        params = {k: v[0] for k, v in parse_qs(urlparse(str(request.url)).query).items()}
        self.requests.append(params)
        start, size = int(params["start"]), int(params["max_results"])
        if start == self.empty_once_at:
            self.empty_once_at = None
            return httpx.Response(200, text=feed([], self.total))
        return httpx.Response(200, text=feed(self.ids[start : start + size], self.total))


def make_client(tmp_path, monkeypatch, api: FakeArxivApi, page_size: int = 2, max_window_papers: int = 100) -> ArxivClient:
    settings = SimpleNamespace(
        base_url="https://export.arxiv.org/api/query",
        namespaces=NAMESPACES,
        rate_limit_delay=0,
        timeout_seconds=1,
        search_category="cs.AI",
        page_size=page_size,
        max_window_papers=max_window_papers,
        pdf_cache_dir=str(tmp_path),
    )
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        arxiv_module.httpx, "AsyncClient", lambda *a, **kw: real_async_client(transport=httpx.MockTransport(api.handler))
    )
    return ArxivClient(settings)


async def test_pages_through_all_results(tmp_path, monkeypatch):
    api = FakeArxivApi([f"2611.0000{i}v1" for i in range(5)])
    client = make_client(tmp_path, monkeypatch, api, page_size=2)

    papers, total = await client.fetch_papers_in_window(FROM, TO)

    assert total == 5
    assert [p.arxiv_id for p in papers] == [f"2611.0000{i}" for i in range(5)]
    assert {p.version for p in papers} == {1}
    assert [r["start"] for r in api.requests] == ["0", "2", "4"]


async def test_query_covers_window_in_ascending_submission_order(tmp_path, monkeypatch):
    api = FakeArxivApi(["2611.00001v1"])
    client = make_client(tmp_path, monkeypatch, api)

    await client.fetch_papers_in_window(FROM, TO)

    request = api.requests[0]
    assert "submittedDate:[202611200600 TO 202611300600]" in request["search_query"]
    assert "cat:cs.AI" in request["search_query"]
    assert request["sortBy"] == "submittedDate"
    assert request["sortOrder"] == "ascending"


async def test_retries_intermittent_empty_page(tmp_path, monkeypatch):
    api = FakeArxivApi([f"2611.0000{i}v1" for i in range(4)], empty_once_at=2)
    client = make_client(tmp_path, monkeypatch, api, page_size=2)

    papers, _ = await client.fetch_papers_in_window(FROM, TO)

    assert len(papers) == 4


async def test_stops_at_safety_cap_and_reports_shortfall(tmp_path, monkeypatch, caplog):
    api = FakeArxivApi([f"2611.0000{i}v1" for i in range(6)])
    client = make_client(tmp_path, monkeypatch, api, page_size=2, max_window_papers=3)

    papers, total = await client.fetch_papers_in_window(FROM, TO)

    assert total == 6
    assert len(papers) == 4  # stops after the page that crossed the cap
    assert "Fetched 4 of 6" in caplog.text


async def test_gives_up_when_api_keeps_returning_empty_pages(tmp_path, monkeypatch, caplog):
    api = FakeArxivApi([], total=10)  # reports results but never serves any
    client = make_client(tmp_path, monkeypatch, api)

    papers, total = await client.fetch_papers_in_window(FROM, TO)

    assert papers == []
    assert total == 10
    assert len(api.requests) == 3  # first attempt + 2 retries
    assert "Fetched 0 of 10" in caplog.text


@pytest.mark.parametrize("status", [500, 503])
async def test_http_errors_raise(tmp_path, monkeypatch, status):
    api = FakeArxivApi(["x"])
    api.handler = lambda request: httpx.Response(status)
    client = make_client(tmp_path, monkeypatch, api)

    with pytest.raises(arxiv_module.ArxivAPIException):
        await client.fetch_papers_in_window(FROM, TO)
