import asyncio
import logging

from fastapi import APIRouter, HTTPException
from src.dependencies import EmbeddingsDep, OpenSearchDep, PrincipalDep
from src.exceptions import SearchUnavailableError
from src.schemas.api.search import HybridSearchRequest, SearchHit, SearchResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/hybrid-search", tags=["hybrid-search"])


@router.post("/", response_model=SearchResponse)
async def hybrid_search(
    request: HybridSearchRequest, opensearch_client: OpenSearchDep, embeddings_service: EmbeddingsDep, principal: PrincipalDep
) -> SearchResponse:
    """Search chunks with BM25, or hybrid BM25 + vector when embeddings are available."""
    query_embedding = None
    if request.use_hybrid and embeddings_service:
        try:
            query_embedding = await embeddings_service.embed_query(request.query)
        except Exception as e:
            logger.warning(f"Query embedding failed, falling back to BM25: {e}")

    try:
        # Synchronous client: run off the event loop so a slow cluster does not
        # stall other requests on this worker.
        results = await asyncio.to_thread(
            opensearch_client.search_unified,
            query=request.query,
            query_embedding=query_embedding,
            size=request.size,
            from_=request.from_,
            categories=request.categories,
            latest=request.latest_papers,
            use_hybrid=query_embedding is not None,
            min_score=request.min_score,
            groups=principal.readable_groups,
        )
    except SearchUnavailableError as e:
        logger.warning(f"Search unavailable: {e}")
        raise HTTPException(status_code=503, detail="Search is temporarily unavailable. Please try again shortly.") from e
    except Exception as e:
        logger.exception("Hybrid search error")
        raise HTTPException(status_code=500, detail="Search failed due to an internal error") from e

    hits = [
        SearchHit(
            arxiv_id=hit.get("arxiv_id", ""),
            title=hit.get("title", ""),
            authors=hit.get("authors"),
            abstract=hit.get("abstract"),
            published_date=hit.get("published_date"),
            pdf_url=hit.get("pdf_url"),
            score=hit.get("score", 0.0),
            highlights=hit.get("highlights"),
            chunk_text=hit.get("chunk_text"),
            chunk_id=hit.get("chunk_id"),
            section_name=hit.get("section_title"),
        )
        for hit in results.get("hits", [])
    ]

    return SearchResponse(
        query=request.query,
        total=results.get("total", 0),
        hits=hits,
        size=request.size,
        **{"from": request.from_},
        search_mode="hybrid" if query_embedding is not None else "bm25",
    )
