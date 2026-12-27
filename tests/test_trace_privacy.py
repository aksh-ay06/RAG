"""Restricted papers must not reach Langfuse, where every user can read every trace."""

import json
from contextlib import contextmanager

import pytest
from httpx import ASGITransport, AsyncClient
from src.auth import hash_api_key
from src.config import AuthSettings, Settings

from tests.test_ask_router_session import make_app, make_fake_embeddings, make_fake_ollama, make_fake_opensearch
from tests.test_stream_router_session import make_app as make_stream_app
from tests.test_stream_router_session import make_fake_ollama as make_streaming_ollama

SECRETS = {"question": "layoff question", "text": "secret passage", "answer": "secret answer", "id": "2301.99999"}


class RecordingLangfuse:
    def __init__(self):
        self.sent = []

    @contextmanager
    def trace_rag_request(self, **kwargs):
        self.sent.append(kwargs)
        yield self

    def update(self, **kwargs):
        self.sent.append(kwargs)

    def end(self):
        pass

    def create_span(self, trace, **kwargs):
        self.sent.append(kwargs)
        return self

    def update_span(self, span, **kwargs):
        self.sent.append(kwargs)


async def traces(path: str, key: str = None, embeddings=None) -> str:
    langfuse = RecordingLangfuse()
    make, ollama = (make_app, make_fake_ollama) if path == "ask" else (make_stream_app, make_streaming_ollama)
    app = make(
        opensearch=make_fake_opensearch([{"arxiv_id": SECRETS["id"], "chunk_text": SECRETS["text"]}]),
        embeddings=embeddings or make_fake_embeddings(),
        ollama=ollama(SECRETS["answer"]) if path == "ask" else ollama([SECRETS["answer"]]),
        langfuse_tracer=langfuse,
        cache=None,
    )
    keys = {hash_api_key("alice-key"): {"user": "alice", "groups": ["research"]}, hash_api_key("bob-key"): {"user": "bob"}}
    app.state.settings = Settings(_env_file=None, auth=AuthSettings(_env_file=None, api_keys=keys))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        response = await client.post(f"/api/v1/{path}", json={"query": SECRETS["question"]}, headers=headers)
    assert response.status_code == 200 and SECRETS["answer"] in response.text
    return json.dumps(langfuse.sent)


@pytest.mark.parametrize("path", ["ask", "stream"])
async def test_nothing_readable_is_traced_for_callers_with_groups(path):
    sent = await traces(path, "alice-key")

    assert [name for name, value in SECRETS.items() if value in sent] == []
    assert '"prompt_length"' in sent and '"total_duration_seconds"' in sent  # still useful for performance


@pytest.mark.parametrize("path", ["ask", "stream"])
@pytest.mark.parametrize("key", [None, "bob-key"])
async def test_public_requests_are_traced_in_full(path, key):
    sent = await traces(path, key)

    assert [name for name, value in SECRETS.items() if value not in sent] == []


async def test_error_messages_do_not_reveal_the_question():
    embeddings = make_fake_embeddings()
    embeddings.embed_query.side_effect = RuntimeError(f"cannot embed {SECRETS['question']}")

    sent = await traces("ask", "alice-key", embeddings)

    assert "RuntimeError" in sent and SECRETS["question"] not in sent
