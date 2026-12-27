import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from src.config import get_settings
from src.db.factory import make_database
from src.routers import hybrid_search, ping
from src.routers.ask import ask_router, stream_router
from src.services.cache.factory import make_cache_client
from src.services.embeddings.factory import make_embeddings_client
from src.services.langfuse.factory import make_langfuse_tracer
from src.services.ollama.factory import make_ollama_client
from src.services.opensearch.factory import make_opensearch_client
from src.services.reranker.client import make_reranker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _prepare_search_index(opensearch_client) -> None:
    """Create the index and RRF pipeline if missing. Never blocks startup: if
    OpenSearch is down, search returns 503 until it recovers."""
    if not opensearch_client.health_check():
        logger.warning("OpenSearch unreachable at startup; search will return 503 until it recovers")
        return
    try:
        opensearch_client.setup_indices(force=False)
        logger.info(f"OpenSearch ready: {opensearch_client.get_index_stats().get('document_count', 0)} chunks indexed")
    except Exception:
        logger.exception("OpenSearch index setup failed; search may be unavailable")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create every service once per worker process and release them on shutdown.

    Only what the API uses is created here: the arXiv client and the Docling PDF
    parser belong to the ingestion pipeline (Airflow), and loading Docling's models
    in each API worker would only waste memory.
    """
    logger.info("Starting RAG API...")
    settings = get_settings()
    app.state.settings = settings

    # Only the health check uses it: answers come from OpenSearch, so a PostgreSQL outage
    # must not keep the API from starting.
    app.state.database = make_database(connect=False)
    app.state.opensearch_client = make_opensearch_client()
    _prepare_search_index(app.state.opensearch_client)

    app.state.embeddings_service = make_embeddings_client(settings, required=False)
    app.state.reranker = make_reranker(settings)
    app.state.ollama_client = make_ollama_client()
    app.state.langfuse_tracer = make_langfuse_tracer()
    app.state.cache_client = await make_cache_client(settings)

    logger.info("API ready")
    yield

    if app.state.embeddings_service:
        await app.state.embeddings_service.close()
    await app.state.cache_client.close()
    app.state.langfuse_tracer.shutdown()
    app.state.database.teardown()
    logger.info("API shutdown complete")


app = FastAPI(
    title="arXiv Paper Curator API",
    description="Personal arXiv CS.AI paper curator with RAG capabilities",
    version=os.getenv("APP_VERSION", "0.1.0"),
    lifespan=lifespan,
)

app.include_router(ping.router, prefix="/api/v1")  # Health check endpoint
app.include_router(hybrid_search.router, prefix="/api/v1")  # Search chunks with BM25/hybrid
app.include_router(ask_router, prefix="/api/v1")  # RAG question answering with LLM
app.include_router(stream_router, prefix="/api/v1")  # Streaming RAG responses


if __name__ == "__main__":
    uvicorn.run(app, port=8000, host="0.0.0.0")
