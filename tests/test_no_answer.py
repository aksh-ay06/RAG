"""What happens when the readable papers do not contain an answer."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from src import gradio_app
from src.dependencies import get_reranker
from src.services.rag.service import NO_RESULTS_ANSWER, model_declined, refusal_reason
from src.services.reranker.client import Reranker, passage_text

from tests.test_ask_router_session import (
    make_app,
    make_fake_cache,
    make_fake_embeddings,
    make_fake_langfuse,
    make_fake_ollama,
    make_fake_opensearch,
)
from tests.test_ask_router_session import post_ask as ask
from tests.test_stream_router_session import make_app as make_stream_app
from tests.test_stream_router_session import make_fake_ollama as make_streaming_ollama
from tests.test_stream_router_session import post_stream

CHUNKS = [{"arxiv_id": f"p{i}", "title": f"T{i}", "chunk_text": f"text {i}"} for i in range(5)]
PAYLOAD = {"query": "q", "top_k": 2}


def fake_reranker(scores_by_text: dict, min_relevance: float = 0.0) -> Reranker:
    reranker = Reranker.__new__(Reranker)  # without loading a model
    reranker.candidates, reranker.min_relevance = 20, min_relevance
    reranker.asked = []

    def score(question, passages):
        reranker.asked.append(question)
        return [next(s for text, s in scores_by_text.items() if text in p) for p in passages]

    reranker.score = score
    return reranker


def build(reranker=None, ollama=None, cache=None, make=make_app, chunks=CHUNKS):
    opensearch = make_fake_opensearch(chunks=chunks)
    app = make(
        opensearch=opensearch,
        embeddings=make_fake_embeddings(),
        ollama=ollama or make_fake_ollama(),
        langfuse_tracer=make_fake_langfuse(),
        cache=cache or make_fake_cache(),
    )
    app.dependency_overrides[get_reranker] = lambda: reranker
    return app, opensearch


LOW = {f"text {i}": -5.0 - i for i in range(5)}
MIXED = {"text 0": -3.0, "text 1": 1.0, "text 2": 6.0, "text 3": -1.0, "text 4": -9.0}


async def test_nothing_relevant_is_refused_without_calling_the_llm():
    ollama = make_fake_ollama()
    app, _ = build(fake_reranker(LOW), ollama)

    body = (await ask(app, PAYLOAD)).json()

    assert (body["answered"], body["no_answer_reason"]) == (False, "low_relevance")
    assert body["answer"] == NO_RESULTS_ANSWER
    assert (body["sources"], body["chunks_used"]) == ([], 0)
    ollama.generate.assert_not_awaited()


async def test_reranker_picks_the_best_chunks_from_a_wider_search():
    app, opensearch = build(fake_reranker(MIXED))

    body = (await ask(app, PAYLOAD)).json()

    assert opensearch.search_unified.call_args.kwargs["size"] == 20
    assert body["answered"] is True
    assert [s.rsplit("/", 1)[-1].removesuffix(".pdf") for s in body["sources"]] == ["p2", "p1"]


@pytest.mark.parametrize("text", ["NO_ANSWER", " NO_ANSWER.\n", "**NO_ANSWER**", "NO ANSWER", "They differ. Therefore, I must respond with NO_ANSWER."])
def test_marker_is_recognised(text):
    assert model_declined(text)


def test_ordinary_answers_are_not_mistaken_for_refusals():
    assert not model_declined("No answer key was released, but [arXiv:1] reports 80%.")


def test_citing_a_paper_that_was_not_shown_is_refused():
    prompt = "[1. arXiv:2401.00001]\nIt extends arXiv:cs.LG/0102003."

    assert refusal_reason("Yes [arXiv:2401.00001], see arXiv:cs.LG/0102003.", prompt) is None
    assert refusal_reason("Yes [arXiv:2401.00001] and [arXiv: 2505.12345].", prompt) == "unsupported_citation"
    assert refusal_reason("The excerpts agree.", prompt) is None


async def test_model_declining_becomes_a_normal_refusal():
    app, _ = build(ollama=make_fake_ollama("NO_ANSWER"))

    body = (await ask(app, PAYLOAD)).json()

    assert (body["answered"], body["no_answer_reason"], body["sources"]) == (False, "model_declined", [])


async def test_stream_never_shows_the_marker():
    app, _ = build(ollama=make_streaming_ollama(["NO", "_ANS", "WER", "\n"]), make=make_stream_app)

    _, events = await post_stream(app, PAYLOAD)

    assert not [e for e in events if "chunk" in e]
    assert events[-1]["answered"] is False
    assert "NO_ANSWER" not in json.dumps(events)


async def test_stream_holding_back_loses_no_text():
    app, _ = build(ollama=make_streaming_ollama(["N", "O", " method", " works"]), make=make_stream_app)

    _, events = await post_stream(app, PAYLOAD)

    assert "".join(e.get("chunk", "") for e in events) == "NO method works" == events[-1]["answer"]


async def test_follow_up_is_judged_together_with_the_previous_question():
    cache = make_fake_cache()
    cache.get_session_history = AsyncMock(
        return_value=[{"role": "user", "content": "What is LoRA?"}, {"role": "assistant", "content": "..."}]
    )
    reranker = fake_reranker(MIXED)
    app, opensearch = build(reranker, cache=cache)

    await ask(app, {**PAYLOAD, "query": "What are its limits?", "session_id": "s1"})

    assert opensearch.search_unified.call_args.kwargs["query"] == "What is LoRA? What are its limits?"
    assert reranker.asked == ["What are its limits?", "What is LoRA? What are its limits?"]


def test_reranker_reads_the_section_not_the_repeated_abstract():
    chunk = {"title": "T", "chunk_text": "T\n\nAbstract: long abstract\n\nSection: Results\n\nWe got 80%."}
    assert passage_text(chunk) == "T\nResults\n\nWe got 80%."
    assert passage_text({"title": "T", "chunk_text": "T\n\nAbstract: only"}) == "T\n\nAbstract: only"


@pytest.mark.parametrize("chunks", [[], CHUNKS])
async def test_chat_ui_shows_the_refusal_without_sources(monkeypatch, chunks):
    """Regression: the UI skipped every event containing "sources", so it stayed blank."""
    app, _ = build(ollama=make_streaming_ollama(["NO_ANSWER"]), make=make_stream_app, chunks=chunks)
    client = httpx.AsyncClient
    monkeypatch.setattr(gradio_app.httpx, "AsyncClient", lambda **_: client(transport=httpx.ASGITransport(app=app)))

    updates = [u async for u in gradio_app._stream_chat_turn("q", [], None, 2, False, "llama3.2:1b", "")]

    assert updates[-1][0][-1]["content"] == NO_RESULTS_ANSWER
