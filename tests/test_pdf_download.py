"""PDF downloads must be atomic: a failed download never leaves a file at the cache path."""

from types import SimpleNamespace

import httpx
import pytest

from src.exceptions import PDFDownloadTimeoutError
from src.schemas.arxiv.paper import ArxivPaper
from src.services.arxiv import client as arxiv_module
from src.services.arxiv.client import ArxivClient

FULL_PDF = b"%PDF-1.4\n" + b"x" * 1000 + b"\n%%EOF"


class _FailingStream(httpx.AsyncByteStream):
    """Yields part of the body, then times out, like a connection dropping mid-download."""

    async def __aiter__(self):
        yield FULL_PDF[:100]
        raise httpx.ReadTimeout("connection stalled")


def make_client(tmp_path, monkeypatch, handler, retries: int = 2) -> ArxivClient:
    settings = SimpleNamespace(
        pdf_cache_dir=str(tmp_path),
        rate_limit_delay=0,
        timeout_seconds=1,
        download_max_retries=retries,
        download_retry_delay_base=0,
    )
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        arxiv_module.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(transport=httpx.MockTransport(handler)),
    )
    return ArxivClient(settings)


def make_paper() -> ArxivPaper:
    return ArxivPaper(
        arxiv_id="2301.00001v1",
        title="t",
        authors=["a"],
        abstract="abs",
        published_date="2023-01-01T00:00:00Z",
        categories=["cs.AI"],
        pdf_url="https://arxiv.org/pdf/2301.00001v1",
    )


async def test_successful_download_writes_complete_file_and_no_part_file(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, lambda request: httpx.Response(200, content=FULL_PDF))

    path = await client.download_pdf(make_paper())

    assert path is not None
    assert path.read_bytes() == FULL_PDF
    assert list(tmp_path.glob("*.part")) == []


async def test_interrupted_download_leaves_no_file_behind(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch, lambda request: httpx.Response(200, stream=_FailingStream()))
    paper = make_paper()

    with pytest.raises(PDFDownloadTimeoutError):
        await client.download_pdf(paper)

    assert not client._get_pdf_path(paper.arxiv_id).exists()
    assert list(tmp_path.iterdir()) == []


async def test_next_run_redownloads_after_interrupted_download(tmp_path, monkeypatch):
    """Regression: a truncated file used to be served as a cache hit forever."""
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] <= 2:  # both attempts of the first run fail mid-stream
            return httpx.Response(200, stream=_FailingStream())
        return httpx.Response(200, content=FULL_PDF)

    client = make_client(tmp_path, monkeypatch, flaky)
    paper = make_paper()

    with pytest.raises(PDFDownloadTimeoutError):
        await client.download_pdf(paper)

    path = await client.download_pdf(paper)

    assert path.read_bytes() == FULL_PDF
