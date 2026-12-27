"""FastAPI dependencies: every service is created once at startup (see main.lifespan)."""

from typing import Annotated, Generator, Optional

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session
from src.auth import Principal, authenticate
from src.config import AuthSettings, Settings
from src.db.interfaces.base import BaseDatabase
from src.exceptions import InvalidCredentials
from src.services.cache.client import CacheClient
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.langfuse.client import LangfuseTracer
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient
from src.services.reranker.client import Reranker


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_database(request: Request) -> BaseDatabase:
    return request.app.state.database


def get_db_session(database: Annotated[BaseDatabase, Depends(get_database)]) -> Generator[Session, None, None]:
    with database.get_session() as session:
        yield session


def get_opensearch_client(request: Request) -> OpenSearchClient:
    return request.app.state.opensearch_client


def get_embeddings_service(request: Request) -> Optional[JinaEmbeddingsClient]:
    """None when no Jina API key is configured; search then runs BM25-only."""
    return request.app.state.embeddings_service


def get_ollama_client(request: Request) -> OllamaClient:
    return request.app.state.ollama_client


def get_langfuse_tracer(request: Request) -> LangfuseTracer:
    return request.app.state.langfuse_tracer


def get_cache_client(request: Request) -> Optional[CacheClient]:
    return getattr(request.app.state, "cache_client", None)


def get_reranker(request: Request) -> Optional[Reranker]:
    """None when reranking is disabled or its model could not be loaded."""
    return getattr(request.app.state, "reranker", None)


def get_principal(request: Request) -> Principal:
    settings = getattr(request.app.state, "settings", None)
    try:
        return authenticate(request.headers.get("authorization"), settings.auth if settings else AuthSettings())
    except InvalidCredentials as e:
        raise HTTPException(status_code=401, detail=str(e), headers={"WWW-Authenticate": "Bearer"}) from e


SettingsDep = Annotated[Settings, Depends(get_settings)]
DatabaseDep = Annotated[BaseDatabase, Depends(get_database)]
SessionDep = Annotated[Session, Depends(get_db_session)]
OpenSearchDep = Annotated[OpenSearchClient, Depends(get_opensearch_client)]
EmbeddingsDep = Annotated[Optional[JinaEmbeddingsClient], Depends(get_embeddings_service)]
OllamaDep = Annotated[OllamaClient, Depends(get_ollama_client)]
LangfuseDep = Annotated[LangfuseTracer, Depends(get_langfuse_tracer)]
CacheDep = Annotated[Optional[CacheClient], Depends(get_cache_client)]
RerankerDep = Annotated[Optional[Reranker], Depends(get_reranker)]
PrincipalDep = Annotated[Principal, Depends(get_principal)]
