"""Prompts that fit the model's context, and limits on how much the LLM is asked to do."""

import asyncio

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from src.config import Settings
from src.exceptions import LLMBusyError
from src.services.ollama import client as ollama_module
from src.services.ollama.client import OllamaClient
from src.services.ollama.prompts import estimate_tokens, get_prompt_builder

from tests.test_ask_router_session import make_app, make_fake_embeddings, make_fake_langfuse, make_fake_opensearch, post_ask
from tests.test_stream_router_session import make_app as make_stream_app
from tests.test_stream_router_session import post_stream

PAYLOAD = {"query": "What is attention?", "top_k": 10}
BUILDER = get_prompt_builder()


class SlowOllama(httpx.AsyncBaseTransport):
    """Answers once ``finish`` is set, and records how many requests ran at the same time."""

    def __init__(self):
        self.finish = asyncio.Event()
        self.running = self.most_running = self.started = 0

    async def handle_async_request(self, request):
        self.started += 1
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await self.finish.wait()
        finally:
            self.running -= 1
        return httpx.Response(200, json={"response": "Fine.", "done": True})


def make_llm(monkeypatch, transport=None, **limits) -> OllamaClient:
    if transport:
        real_client = httpx.AsyncClient
        monkeypatch.setattr(ollama_module.httpx, "AsyncClient", lambda **kw: real_client(transport=transport))
    return OllamaClient(Settings(_env_file=None, **limits))


def app_with(llm, chunks=None, make=make_app):
    return make(
        opensearch=make_fake_opensearch(chunks),
        embeddings=make_fake_embeddings(),
        ollama=llm,
        langfuse_tracer=make_fake_langfuse(),
        cache=None,
    )


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


# --- Context size ---------------------------------------------------------------------


@pytest.mark.parametrize("text", ["word " * 900, "∑∂x≤ε " * 700, "注意力机制" * 700])
def test_prompt_never_exceeds_the_budget_and_keeps_rules_and_question(text):
    chunks = [{"arxiv_id": f"p{i}", "chunk_text": text} for i in range(10)]
    history = [{"role": "user", "content": text}, {"role": "assistant", "content": "short"}] * 5

    kept, kept_history = BUILDER.fit("The question?", chunks, history, 3000)
    prompt = BUILDER.create_rag_prompt("The question?", kept, kept_history)

    assert estimate_tokens(prompt) <= 3000
    assert prompt.startswith(BUILDER.system_prompt)
    assert "The question?" in prompt
    assert kept[0]["arxiv_id"] == "p0" and kept[0]["chunk_text"]


def test_whole_chunks_are_kept_best_first_and_newest_history_wins():
    chunks = [{"arxiv_id": f"p{i}", "chunk_text": "x" * 1500} for i in range(5)]
    history = [{"role": "user", "content": f"{i} " + "y" * 300} for i in range(10)]

    kept, kept_history = BUILDER.fit("q", chunks, history, 2500)

    assert 0 < len(kept) < 5 and kept == chunks[: len(kept)]
    assert 0 < len(kept_history) < 10 and kept_history == history[-len(kept_history) :]


def test_nothing_is_dropped_when_it_all_fits():
    chunks = [{"arxiv_id": "p1", "chunk_text": "a"}, {"arxiv_id": "p2", "chunk_text": "b"}]
    history = [{"role": "user", "content": "earlier"}]

    assert BUILDER.fit("q", chunks, history, 5000) == (chunks, history)


async def test_only_papers_the_model_was_shown_are_listed_as_sources(monkeypatch):
    transport = SlowOllama()
    transport.finish.set()
    llm = make_llm(monkeypatch, transport, ollama_num_ctx=2048)
    chunks = [{"arxiv_id": f"2301.0000{i}", "chunk_text": "z" * 2000} for i in range(9)]

    body = (await post_ask(app_with(llm, chunks), PAYLOAD)).json()

    assert 0 < body["chunks_used"] < 9
    assert len(body["sources"]) == body["chunks_used"]


# --- Load -----------------------------------------------------------------------------


async def test_requests_take_turns_and_the_overflow_is_refused_at_once(monkeypatch):
    transport = SlowOllama()
    llm = make_llm(monkeypatch, transport, ollama_max_concurrent=1, ollama_max_waiting=1)
    app = app_with(llm)

    accepted = [asyncio.create_task(post_ask(app, PAYLOAD)) for _ in range(2)]
    await until(lambda: llm._admitted == 2)
    refused = await post_ask(app, PAYLOAD)
    stream_status, _ = await post_stream(app_with(llm, make=make_stream_app), PAYLOAD)
    transport.finish.set()

    assert refused.status_code == 503 and refused.headers["retry-after"]
    assert stream_status == 503
    assert [r.status_code for r in await asyncio.gather(*accepted)] == [200, 200]
    assert transport.most_running == 1
    llm.ensure_capacity()  # every place was given back


async def test_waiting_too_long_gives_up_and_frees_the_place(monkeypatch):
    transport = SlowOllama()
    llm = make_llm(monkeypatch, transport, ollama_max_waiting=1, ollama_queue_timeout=0.05)

    first = asyncio.create_task(llm.generate("m", "p"))
    await until(lambda: transport.running == 1)
    with pytest.raises(LLMBusyError):
        await llm.generate("m", "p")

    assert llm._admitted == 1
    transport.finish.set()
    await first
    assert llm._admitted == 0


async def test_abandoned_requests_free_their_place(monkeypatch):
    transport = SlowOllama()
    llm = make_llm(monkeypatch, transport, ollama_max_waiting=1)

    async def consume():
        async for _ in llm.generate_stream("m", "p"):
            pass

    running, waiting = asyncio.create_task(consume()), None
    await until(lambda: transport.running == 1)
    waiting = asyncio.create_task(consume())
    await until(lambda: llm._admitted == 2)
    for task in (waiting, running):
        task.cancel()
    await asyncio.gather(waiting, running, return_exceptions=True)

    assert llm._admitted == 0
    transport.finish.set()
    assert (await llm.generate("m", "p"))["response"] == "Fine."


@pytest.mark.parametrize("path, make", [("ask", make_app), ("stream", make_stream_app)])
async def test_only_allowed_models_can_be_requested(monkeypatch, path, make):
    transport = SlowOllama()
    transport.finish.set()
    llm = make_llm(monkeypatch, transport, ollama_model="small", ollama_allowed_models=["medium"])

    async with AsyncClient(transport=ASGITransport(app=app_with(llm, make=make)), base_url="http://test") as client:
        statuses = {
            model: (await client.post(f"/api/v1/{path}", json={"query": "q", "model": model})).status_code
            for model in ("huge", "medium", None)
        }

    assert statuses == {"huge": 400, "medium": 200, None: 200}
    assert transport.started == 2


def test_answer_may_not_take_the_whole_context():
    with pytest.raises(ValueError, match="OLLAMA_MAX_ANSWER_TOKENS"):
        Settings(_env_file=None, ollama_num_ctx=2048, ollama_max_answer_tokens=1500)
