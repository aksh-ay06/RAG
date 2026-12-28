"""The RAG pipeline shared by the /ask and /stream endpoints.

retrieve -> build prompt -> generate -> persist. The routers only adapt it to
their response format (one JSON response vs. server-sent events).
"""

import asyncio
import logging
import re
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import AsyncIterator, Dict, List, Optional, Tuple

from src.auth import ANONYMOUS, Principal
from src.exceptions import OllamaException
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.cache.client import CacheClient
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.tracer import RAGTracer
from src.services.ollama.client import OllamaClient
from src.services.ollama.prompts import get_prompt_builder
from src.services.opensearch.client import OpenSearchClient
from src.services.reranker.client import Reranker
from src.utils.arxiv_ids import pdf_url

logger = logging.getLogger(__name__)

# The same words whether nothing exists or the caller may not read it: saying "you do not
# have access" would confirm that a restricted paper on the topic exists.
NO_RESULTS_ANSWER = "I couldn't find an answer to this in the papers available to you."

NO_MATCH = "no_match"
LOW_RELEVANCE = "low_relevance"
MODEL_DECLINED = "model_declined"


UNSUPPORTED_CITATION = "unsupported_citation"

# Small models also write it with a space, or explain first and end with it.
_DECLINED = re.compile(r"\bNO[_ ]ANSWER\b")
_CITATION = re.compile(r"arXiv:\s*((?:[a-z\-]+(?:\.[A-Z]{2})?/)?\d[\d.]*\d)", re.IGNORECASE)


def model_declined(answer: str) -> bool:
    return bool(_DECLINED.search(answer))


def refusal_reason(answer: str, prompt: str) -> Optional[str]:
    """Why this answer must not be shown, or None if it may be.

    A cited ID that appears nowhere in the prompt was made up, so what it supports was too.
    """
    if model_declined(answer):
        return MODEL_DECLINED
    if any(cited not in prompt for cited in _CITATION.findall(answer)):
        return UNSUPPORTED_CITATION
    return None


@dataclass
class Retrieval:
    chunks: List[Dict[str, str]]
    sources: List[str]
    search_mode: str  # the mode actually used: "hybrid", or "bm25" if embeddings were unavailable
    no_answer_reason: Optional[str] = None  # set when chunks is empty


def _arxiv_ids(chunks: List[Dict[str, str]]) -> List[str]:
    return [chunk["arxiv_id"] for chunk in chunks if chunk["arxiv_id"]]


def _sources(chunks: List[Dict[str, str]]) -> List[str]:
    return list(dict.fromkeys(pdf_url(arxiv_id) for arxiv_id in _arxiv_ids(chunks)))  # dedupe, keep rank order


class RAGService:
    def __init__(
        self,
        opensearch: OpenSearchClient,
        embeddings: Optional[JinaEmbeddingsClient],
        llm: OllamaClient,
        cache: Optional[CacheClient],
        tracer: RAGTracer,
        reranker: Optional[Reranker] = None,
        principal: Principal = ANONYMOUS,
    ):
        self.opensearch = opensearch
        self.embeddings = embeddings
        self.llm = llm
        self.cache = cache
        self.tracer = tracer
        self.reranker = reranker
        self.principal = principal
        self._generation: Optional[int] = None  # of the corpus, when this request started

    async def load_context(self, request: AskRequest, session_id: str, has_session: bool) -> Tuple[List[dict], Optional[AskResponse]]:
        """Session history for session requests, or a cached answer for stateless ones.

        The cache fails open, so neither lookup can fail the request.
        """
        if not self.cache:
            return [], None
        try:
            if has_session:
                return await self.cache.get_session_history(session_id, self.principal.session_owner), None
            self._generation = await self.cache.corpus_generation()
            cached = await self.cache.find_cached_response(
                request, self.principal.readable_groups, generation=self._generation
            )
        except Exception as e:
            # CacheClient already fails open; this guards the request against any
            # other cache implementation or bug. The cache is never worth a failure.
            logger.warning(f"Cache unavailable while loading context, continuing without it: {e}")
            return [], None
        if cached:
            # Otherwise a follow-up would not know what it follows.
            await self._record_turn(request, cached, session_id)
        return [], cached

    async def retrieve(self, request: AskRequest, trace=None, history: Optional[List[dict]] = None) -> Retrieval:
        """Find the chunks to answer from, among papers the caller may read.

        With a reranker, returns no chunks when even the best one is not relevant enough
        to answer from. A follow-up such as "what are its limits?" means nothing alone, so
        it is searched together with the previous question and judged both ways.

        Hybrid search degrades to BM25 when embeddings are unavailable.
        :raises SearchUnavailableError: if OpenSearch cannot answer
        """
        previous = next((m["content"] for m in reversed(history or []) if m["role"] == "user"), None)
        search_query = f"{previous} {request.query}" if previous else request.query
        query_embedding = await self._embed_query(request, search_query, trace)

        with self.tracer.trace_search(trace, request.query, request.top_k) as search_span:
            # The OpenSearch client is synchronous; run it off the event loop so a
            # slow cluster does not stall every other request on this worker.
            results = await asyncio.to_thread(
                self.opensearch.search_unified,
                query=search_query,
                query_embedding=query_embedding,
                size=max(request.top_k, self.reranker.candidates) if self.reranker else request.top_k,
                from_=0,
                categories=request.categories,
                use_hybrid=query_embedding is not None,
                min_score=0.0,
                groups=self.principal.readable_groups,
            )
            hits = results.get("hits", [])
            reason = None if hits else NO_MATCH
            if self.reranker and hits:
                hits = await self.reranker.rerank(list(dict.fromkeys([request.query, search_query])), hits)
                if hits[0]["relevance"] < self.reranker.min_relevance:
                    hits, reason = [], LOW_RELEVANCE
            hits = hits[: request.top_k]
            chunks = [{"arxiv_id": hit.get("arxiv_id", ""), "chunk_text": hit.get("chunk_text", hit.get("abstract", ""))} for hit in hits]
            arxiv_ids = _arxiv_ids(chunks)
            self.tracer.end_search(search_span, chunks, arxiv_ids, results.get("total", 0))

        return Retrieval(
            chunks=chunks,
            sources=_sources(chunks),
            search_mode="hybrid" if query_embedding is not None else "bm25",
            no_answer_reason=reason,
        )

    async def _embed_query(self, request: AskRequest, search_query: str, trace) -> Optional[List[float]]:
        if not (request.use_hybrid and self.embeddings):
            return None
        with self.tracer.trace_embedding(trace, search_query) as outcome:
            try:
                return await self.embeddings.embed_query(search_query)
            except Exception as e:
                logger.warning(f"Query embedding failed, falling back to BM25: {e}")
                outcome.fail(e)
                return None

    def build_prompt(
        self, request: AskRequest, retrieval: Retrieval, history: List[dict], trace=None
    ) -> Tuple[str, Retrieval]:
        """The prompt, and the retrieval reduced to the chunks that fit in it, so that only
        papers the model was shown are listed as sources."""
        builder = get_prompt_builder()
        chunks, kept_history = builder.fit(request.query, retrieval.chunks, history, self.llm.prompt_token_budget)
        if len(chunks) < len(retrieval.chunks) or len(kept_history) < len(history or []):
            logger.info(
                f"Prompt limited to {len(chunks)} of {len(retrieval.chunks)} chunks and "
                f"{len(kept_history)} of {len(history or [])} history messages"
            )
        with self.tracer.trace_prompt_construction(trace, chunks) as prompt_span:
            prompt = builder.create_rag_prompt(request.query, chunks, kept_history or None)
            self.tracer.end_prompt(prompt_span, prompt)
        return prompt, replace(retrieval, chunks=chunks, sources=_sources(chunks))

    async def generate(self, request: AskRequest, prompt: str, trace=None) -> str:
        """Generate an answer from exactly ``prompt`` (the prompt that was traced)."""
        with self.tracer.trace_generation(trace, request.model, prompt) as gen_span:
            response = await self.llm.generate(model=request.model, prompt=prompt, options=self.llm.generation_options)
            if not response or "response" not in response:
                raise OllamaException("Ollama returned no response")
            answer = response["response"]
            self.tracer.end_generation(gen_span, answer, request.model)
        return answer

    async def generate_stream(self, request: AskRequest, prompt: str, trace=None) -> AsyncIterator[str]:
        """Stream answer tokens generated from exactly ``prompt``.

        :raises OllamaException: if the stream fails or ends before completion
        """
        with self.tracer.trace_generation(trace, request.model, prompt) as gen_span:
            answer = ""
            completed = False
            stream = self.llm.generate_stream(model=request.model, prompt=prompt, options=self.llm.generation_options)
            # Closed explicitly so a client that disconnects frees its turn at once.
            async with aclosing(stream):
                async for chunk in stream:
                    if chunk.get("response"):
                        answer += chunk["response"]
                        yield chunk["response"]
                    if chunk.get("done"):
                        completed = True
                        break
            if not completed:
                raise OllamaException("Ollama stream ended before completion")
            self.tracer.end_generation(gen_span, answer, request.model)

    async def persist(self, request: AskRequest, response: AskResponse, session_id: str, has_session: bool) -> None:
        """Record the turn in session history and, for stateless requests, the answer cache.

        Awaited (not fire-and-forget) so the write cannot be lost to task garbage
        collection or a client disconnect; Redis timeouts keep it short.
        """
        if not self.cache:
            return
        await self._record_turn(request, response, session_id)
        if not has_session:
            try:
                await self.cache.store_response(
                    request, response, self.principal.readable_groups, generation=self._generation
                )
            except Exception as e:
                logger.warning(f"Could not cache response: {e}")

    async def _record_turn(self, request: AskRequest, response: AskResponse, session_id: str) -> None:
        try:
            await self.cache.append_to_session_history(
                session_id, request.query, response.answer, self.principal.session_owner
            )
        except Exception as e:
            logger.warning(f"Could not record session history for {session_id}: {e}")
