"""RAG question answering: /ask (one JSON response) and /stream (server-sent events)."""

import json
import logging
import time
import uuid
from contextlib import ExitStack, aclosing
from typing import AsyncIterator, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from src.auth import ANONYMOUS
from src.dependencies import CacheDep, EmbeddingsDep, LangfuseDep, OllamaDep, OpenSearchDep, PrincipalDep, RerankerDep
from src.exceptions import LLMBusyError, OllamaConnectionError, OllamaTimeoutError, SearchUnavailableError
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.langfuse.tracer import RAGTracer
from src.services.ollama.prompts import NO_ANSWER_MARKER
from src.services.rag.service import NO_RESULTS_ANSWER, RAGService, Retrieval, refusal_reason

logger = logging.getLogger(__name__)

ask_router = APIRouter(tags=["ask"])
stream_router = APIRouter(tags=["stream"])

# Cached answers are replayed through the stream in pieces of this many characters.
CACHED_REPLAY_CHUNK_CHARS = 20

# Dependency outages map to 503 so clients and monitoring can tell "temporarily
# unavailable, retry later" from a bug (500) or an empty result (200).
UNAVAILABLE_ERRORS = {
    SearchUnavailableError: "Search is temporarily unavailable. Please try again shortly.",
    OllamaConnectionError: "The language model is temporarily unavailable. Please try again shortly.",
    OllamaTimeoutError: "The language model timed out. Please try again shortly.",
    LLMBusyError: "Too many questions are being answered right now. Please try again shortly.",
}
RETRY_AFTER_SECONDS = 30


def _unavailable_message(error: Exception) -> Optional[str]:
    for error_type, message in UNAVAILABLE_ERRORS.items():
        if isinstance(error, error_type):
            return message
    return None


def _http_error(error: Exception) -> HTTPException:
    message = _unavailable_message(error)
    if message:
        logger.warning(f"Dependency unavailable: {type(error).__name__}: {error}")
        headers = {"Retry-After": str(RETRY_AFTER_SECONDS)} if isinstance(error, LLMBusyError) else None
        return HTTPException(status_code=503, detail=message, headers=headers)
    logger.exception("Error processing request")
    return HTTPException(status_code=500, detail="An error occurred processing your request")


def _make_service(opensearch, embeddings, ollama, langfuse, cache, reranker, principal) -> RAGService:
    return RAGService(
        opensearch=opensearch,
        embeddings=embeddings,
        llm=ollama,
        cache=cache,
        # Someone without groups can only reach public text, history and cache included.
        tracer=RAGTracer(langfuse, record_text=principal.readable_groups == ANONYMOUS.readable_groups),
        reranker=reranker,
        principal=principal,
    )


def _with_model(request: AskRequest, ollama) -> AskRequest:
    """The request with its model filled in, refusing models that are not allowed.

    Otherwise a caller could load any installed model, however large.
    """
    model = request.model or ollama.default_model
    if model not in ollama.allowed_models:
        raise HTTPException(status_code=400, detail=f"Model not allowed. Choose one of: {', '.join(ollama.allowed_models)}")
    return request.model_copy(update={"model": model})


def _start_session(request: AskRequest) -> tuple[str, bool]:
    return request.session_id or uuid.uuid4().hex, request.session_id is not None


def _response(request: AskRequest, answer: str, retrieval: Retrieval, session_id: str) -> AskResponse:
    return AskResponse(
        query=request.query,
        answer=answer,
        sources=retrieval.sources,
        chunks_used=len(retrieval.chunks),
        search_mode=retrieval.search_mode,
        session_id=session_id,
    )


def _no_answer(request: AskRequest, retrieval: Retrieval, session_id: str, reason: Optional[str]) -> AskResponse:
    """No sources: listing papers next to "no answer" would suggest they support one."""
    return AskResponse(
        query=request.query,
        answer=NO_RESULTS_ANSWER,
        sources=[],
        chunks_used=0,
        search_mode=retrieval.search_mode,
        session_id=session_id,
        answered=False,
        no_answer_reason=reason,
    )


@ask_router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    ollama_client: OllamaDep,
    langfuse_tracer: LangfuseDep,
    cache_client: CacheDep,
    reranker: RerankerDep,
    principal: PrincipalDep,
) -> AskResponse:
    """Answer a question from the indexed papers."""
    service = _make_service(
        opensearch_client, embeddings_service, ollama_client, langfuse_tracer, cache_client, reranker, principal
    )
    request = _with_model(request, ollama_client)
    session_id, has_session = _start_session(request)
    started = time.monotonic()

    with service.tracer.trace_request(request.query, session_id) as trace:
        try:
            history, cached = await service.load_context(request, session_id, has_session)
            if cached:
                return cached.model_copy(update={"cached": True, "session_id": session_id})

            retrieval = await service.retrieve(request, trace, history)
            if not retrieval.chunks:
                response = _no_answer(request, retrieval, session_id, retrieval.no_answer_reason)
                service.tracer.end_request(trace, response.answer, time.monotonic() - started)
                return response

            prompt, retrieval = service.build_prompt(request, retrieval, history, trace)
            answer = await service.generate(request, prompt, trace)
            reason = refusal_reason(answer, prompt)
            if reason:
                response = _no_answer(request, retrieval, session_id, reason)
            else:
                response = _response(request, answer, retrieval, session_id)

            service.tracer.end_request(trace, response.answer, time.monotonic() - started)
            await service.persist(request, response, session_id, has_session)
            return response

        except HTTPException:
            raise
        except Exception as e:
            raise _http_error(e) from e


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _no_answer_event(response: AskResponse) -> str:
    fields = {"answer", "sources", "chunks_used", "answered", "no_answer_reason", "session_id"}
    return _sse({**response.model_dump(include=fields), "done": True})


async def _stream_events(service, request, session_id, has_session, history, cached, retrieval, trace, started) -> AsyncIterator[str]:
    if cached:
        yield _sse({"sources": cached.sources, "chunks_used": cached.chunks_used, "search_mode": cached.search_mode, "session_id": session_id})
        for i in range(0, len(cached.answer), CACHED_REPLAY_CHUNK_CHARS):
            yield _sse({"chunk": cached.answer[i : i + CACHED_REPLAY_CHUNK_CHARS]})
        yield _sse(
            {
                "answer": cached.answer,
                "cached": True,
                "answered": cached.answered,
                "no_answer_reason": cached.no_answer_reason,
                "session_id": session_id,
                "done": True,
            }
        )
        return

    if not retrieval.chunks:
        yield _no_answer_event(_no_answer(request, retrieval, session_id, retrieval.no_answer_reason))
        return

    try:
        prompt, retrieval = service.build_prompt(request, retrieval, history, trace)
        yield _sse({"sources": retrieval.sources, "chunks_used": len(retrieval.chunks), "search_mode": retrieval.search_mode, "session_id": session_id})

        answer = ""
        sent = 0
        async with aclosing(service.generate_stream(request, prompt, trace)) as tokens:
            async for token in tokens:
                answer += token
                # Hold the first characters back until they cannot be the start of NO_ANSWER,
                # so a plain refusal never shows the marker. If the model declines later, the
                # final event replaces what was streamed.
                if answer.strip().replace(" ", "_").startswith(NO_ANSWER_MARKER) or NO_ANSWER_MARKER.startswith(
                    answer.strip().replace(" ", "_")
                ):
                    continue
                yield _sse({"chunk": answer[sent:]})
                sent = len(answer)

        reason = refusal_reason(answer, prompt)
        if reason:
            response = _no_answer(request, retrieval, session_id, reason)
            service.tracer.end_request(trace, response.answer, time.monotonic() - started)
            await service.persist(request, response, session_id, has_session)
            yield _no_answer_event(response)
            return
        service.tracer.end_request(trace, answer, time.monotonic() - started)
        # Persist before the final event: once "done" is sent the client may
        # disconnect, which would cancel anything still pending.
        await service.persist(request, _response(request, answer, retrieval, session_id), session_id, has_session)
        yield _sse({"answer": answer, "answered": True, "session_id": session_id, "done": True})

    except Exception as e:
        message = _unavailable_message(e) or "An error occurred processing your request"
        logger.exception("Streaming generation failed")
        yield _sse({"error": message, "session_id": session_id, "done": True})


@stream_router.post("/stream")
async def ask_question_stream(
    request: AskRequest,
    opensearch_client: OpenSearchDep,
    embeddings_service: EmbeddingsDep,
    ollama_client: OllamaDep,
    langfuse_tracer: LangfuseDep,
    cache_client: CacheDep,
    reranker: RerankerDep,
    principal: PrincipalDep,
) -> StreamingResponse:
    """Answer a question as server-sent events: metadata, answer chunks, then a final ``done`` event.

    Context loading and retrieval happen before the response starts, so an outage
    there is a proper HTTP 503. Only failures during generation are reported as an
    ``error`` event, since the 200 status has already been sent by then.
    """
    service = _make_service(
        opensearch_client, embeddings_service, ollama_client, langfuse_tracer, cache_client, reranker, principal
    )
    request = _with_model(request, ollama_client)
    session_id, has_session = _start_session(request)
    started = time.monotonic()

    # One trace covers retrieval (before the response starts) and generation (while
    # streaming), so it is held open across both and closed when the stream ends.
    trace_scope = ExitStack()
    trace = trace_scope.enter_context(service.tracer.trace_request(request.query, session_id))
    try:
        history, cached = await service.load_context(request, session_id, has_session)
        retrieval = None if cached else await service.retrieve(request, trace, history)
        if retrieval and retrieval.chunks:
            ollama_client.ensure_capacity()  # while a 503 can still be sent
    except Exception as e:
        trace_scope.__exit__(type(e), e, e.__traceback__)
        raise _http_error(e) from e

    async def events() -> AsyncIterator[str]:
        with trace_scope:
            stream = _stream_events(service, request, session_id, has_session, history, cached, retrieval, trace, started)
            async with aclosing(stream):
                async for event in stream:
                    yield event

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive"})
