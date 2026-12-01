"""The prompt actually sent to Ollama must contain the conversation history."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.services.ollama.client import OllamaClient

CHUNKS = [{"arxiv_id": "2301.00001", "chunk_text": "Attention is all you need."}]
HISTORY = [
    {"role": "user", "content": "PREVIOUS-QUESTION-MARKER"},
    {"role": "assistant", "content": "PREVIOUS-ANSWER-MARKER"},
]


def make_client() -> OllamaClient:
    return OllamaClient(
        SimpleNamespace(
            ollama_host="http://ollama.invalid",
            ollama_timeout=1,
            ollama_health_timeout=1,
            ollama_temperature=0.2,
            ollama_top_p=0.5,
        )
    )


async def test_generate_rag_answer_sends_history_in_prompt():
    client = make_client()
    client.generate = AsyncMock(return_value={"response": "answer"})

    await client.generate_rag_answer(query="Follow-up?", chunks=CHUNKS, model="m", history=HISTORY)

    sent_prompt = client.generate.call_args.kwargs["prompt"]
    assert "PREVIOUS-QUESTION-MARKER" in sent_prompt
    assert "PREVIOUS-ANSWER-MARKER" in sent_prompt


async def test_generate_rag_answer_stream_sends_history_in_prompt():
    client = make_client()
    sent = {}

    async def fake_stream(**kwargs):
        sent.update(kwargs)
        yield {"done": True}

    client.generate_stream = fake_stream

    async for _ in client.generate_rag_answer_stream(query="Follow-up?", chunks=CHUNKS, model="m", history=HISTORY):
        pass

    assert "PREVIOUS-QUESTION-MARKER" in sent["prompt"]
    assert "PREVIOUS-ANSWER-MARKER" in sent["prompt"]


async def test_prompt_without_history_has_no_history_section():
    client = make_client()
    client.generate = AsyncMock(return_value={"response": "answer"})

    await client.generate_rag_answer(query="Q?", chunks=CHUNKS, model="m")

    assert "Conversation History" not in client.generate.call_args.kwargs["prompt"]


async def test_sampling_parameters_are_sent_as_ollama_options():
    """Ollama ignores top-level "temperature"; it must be inside "options"."""
    client = make_client()
    client.generate = AsyncMock(return_value={"response": "answer"})

    await client.generate_rag_answer(query="Q?", chunks=CHUNKS, model="m")

    kwargs = client.generate.call_args.kwargs
    assert kwargs["options"] == {"temperature": 0.2, "top_p": 0.5}
    assert "temperature" not in kwargs
