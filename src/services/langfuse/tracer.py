"""Simple, efficient Langfuse tracing utility for RAG pipeline."""

import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from .client import LangfuseTracer

NOT_RECORDED = "[not recorded: the caller can read restricted papers]"


class EmbeddingOutcome:
    """Result of a traced embedding call (success unless ``fail`` is called)."""

    def __init__(self, record_text: bool = False):
        self.record_text = record_text
        self.error: Optional[str] = None

    def fail(self, error: Exception) -> None:
        # The message could quote the question.
        self.error = f"{type(error).__name__}: {error}" if self.record_text else type(error).__name__

    def as_dict(self) -> Dict[str, Any]:
        return {"success": self.error is None, **({"error": self.error} if self.error else {})}


class RAGTracer:
    """Clean, purpose-built tracer for RAG operations.

    Everyone with a Langfuse login can read every trace, so text goes in only when
    ``record_text`` is set. Otherwise traces hold timings, sizes and counts: no questions,
    prompts, answers or paper IDs, since any of them can repeat or reveal a restricted paper.
    """

    def __init__(self, tracer: LangfuseTracer, record_text: bool = False):
        self.tracer = tracer
        self.record_text = record_text

    def _text(self, **texts: str) -> Dict[str, Any]:
        """Each text's length, and the text itself if it may be recorded."""
        lengths = {f"{name}_length": len(text) for name, text in texts.items()}
        return {**texts, **lengths} if self.record_text else lengths

    @contextmanager
    def trace_request(self, query: str, session_id: str, user_id: str = "api_user"):
        """Main request trace, grouped in Langfuse by the conversation's session ID."""
        with self.tracer.trace_rag_request(
            query=query if self.record_text else NOT_RECORDED,
            user_id=user_id,
            session_id=session_id,
            metadata={"simplified_tracing": True, "text_recorded": self.record_text},
        ) as trace:
            yield trace

    @contextmanager
    def trace_embedding(self, trace, query: str):
        """Query embedding operation with timing.

        Yields an ``EmbeddingOutcome``; call ``.fail(error)`` on it if embedding
        failed, so the span records the failure instead of success.
        """
        start_time = time.monotonic()
        span = self.tracer.create_span(trace=trace, name="query_embedding", input_data=self._text(query=query))
        outcome = EmbeddingOutcome(self.record_text)
        try:
            yield outcome
        finally:
            if span:
                duration_ms = round((time.monotonic() - start_time) * 1000, 2)
                self.tracer.update_span(span=span, output={"embedding_duration_ms": duration_ms, **outcome.as_dict()})
                span.end()

    @contextmanager
    def trace_search(self, trace, query: str, top_k: int):
        """Search operation with timing."""
        span = self.tracer.create_span(trace=trace, name="search_retrieval", input_data={**self._text(query=query), "top_k": top_k})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_search(self, span, chunks: List[Dict], arxiv_ids: List[str], total_hits: int):
        """End search span with essential results."""
        if not span:
            return

        self.tracer.update_span(
            span=span,
            output={
                "chunks_returned": len(chunks),
                "unique_papers": len(set(arxiv_ids)),
                "total_hits": total_hits,
                **({"arxiv_ids": list(set(arxiv_ids))} if self.record_text else {}),
            },
        )

    @contextmanager
    def trace_prompt_construction(self, trace, chunks: List[Dict]):
        """Prompt building with timing."""
        span = self.tracer.create_span(trace=trace, name="prompt_construction", input_data={"chunk_count": len(chunks)})
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_prompt(self, span, prompt: str):
        """End prompt span with final prompt."""
        if not span:
            return

        # The prompt itself is in the llm_generation input.
        self.tracer.update_span(span=span, output={"prompt_length": len(prompt)})

    @contextmanager
    def trace_generation(self, trace, model: str, prompt: str):
        """LLM generation with timing."""
        span = self.tracer.create_span(
            trace=trace, name="llm_generation", input_data={"model": model, **self._text(prompt=prompt)}
        )
        try:
            yield span
        finally:
            if span:
                span.end()

    def end_generation(self, span, response: str, model: str):
        """End generation span with response."""
        if not span:
            return

        self.tracer.update_span(span=span, output={**self._text(response=response), "model_used": model})

    def end_request(self, trace, response: str, total_duration: float):
        """End main request trace."""
        if not trace:
            return

        try:
            trace.update(
                output={**self._text(answer=response), "total_duration_seconds": round(total_duration, 3)}
            )
        except Exception:
            # Silently fail - don't break the request for tracing issues
            pass
