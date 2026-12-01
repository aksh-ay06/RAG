import logging
from typing import Optional

from src.config import Settings, get_settings

from .jina_client import JinaEmbeddingsClient

logger = logging.getLogger(__name__)


def make_embeddings_client(settings: Optional[Settings] = None, required: bool = True) -> Optional[JinaEmbeddingsClient]:
    """Create the Jina embeddings client.

    :param required: If True (indexing), a missing API key is an error. If False
        (the API), return None and let search degrade to BM25-only, since keyword
        search works without embeddings.
    """
    settings = settings or get_settings()
    if not settings.jina_api_key:
        if required:
            raise ValueError("Jina API key is not set (JINA_API_KEY)")
        logger.warning("JINA_API_KEY is not set: hybrid search is disabled, serving BM25-only results")
        return None
    return JinaEmbeddingsClient(
        api_key=settings.jina_api_key, model=settings.jina_model, dimensions=settings.opensearch.vector_dimension
    )
