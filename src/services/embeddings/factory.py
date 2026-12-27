import logging
from typing import Optional, Union

from src.config import Settings, get_settings

from .jina_client import JinaEmbeddingsClient
from .local_client import LocalEmbeddingsClient

logger = logging.getLogger(__name__)


def make_embeddings_client(
    settings: Optional[Settings] = None, required: bool = True
) -> Optional[Union[JinaEmbeddingsClient, LocalEmbeddingsClient]]:
    """Create the configured embeddings client (EMBEDDING__PROVIDER).

    :param required: If True (indexing), a missing API key is an error. If False
        (the API), return None and let search degrade to BM25-only, since keyword
        search works without embeddings.
    """
    settings = settings or get_settings()
    if settings.embedding.provider == "local":
        return LocalEmbeddingsClient(
            model=settings.embedding.local_model,
            dimensions=settings.opensearch.vector_dimension,
            query_prefix=settings.embedding.local_query_prefix,
            batch_size=settings.embedding.local_batch_size,
        )
    if not settings.jina_api_key:
        if required:
            raise ValueError("Jina API key is not set (JINA_API_KEY)")
        logger.warning("JINA_API_KEY is not set: hybrid search is disabled, serving BM25-only results")
        return None
    return JinaEmbeddingsClient(
        api_key=settings.jina_api_key, model=settings.jina_model, dimensions=settings.opensearch.vector_dimension
    )
