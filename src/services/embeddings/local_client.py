import asyncio
import logging
from functools import lru_cache
from typing import List

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model(name: str):
    # Imported here: it pulls in torch, which deployments using Jina do not need to load.
    from sentence_transformers import SentenceTransformer

    logger.info(f"Loading local embedding model {name}")
    return SentenceTransformer(name, device="cpu")


class LocalEmbeddingsClient:
    """Embeddings computed on this machine. Same interface as ``JinaEmbeddingsClient``."""

    def __init__(self, model: str, dimensions: int, query_prefix: str = "", batch_size: int = 4):
        """:raises ValueError: if the model's output does not fit the index"""
        self.model = model
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self._encoder = _load_model(model)
        actual = self._encoder.get_sentence_embedding_dimension()
        if actual != dimensions:
            raise ValueError(f"{model} produces {actual} dimensions but the index expects {dimensions}: set OPENSEARCH__VECTOR_DIMENSION={actual}")

    def _encode(self, texts: List[str]) -> List[List[float]]:
        return self._encoder.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    async def embed_passages(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """``batch_size`` is the API client's request size and is not used here."""
        return await asyncio.to_thread(self._encode, texts)

    async def embed_query(self, query: str) -> List[float]:
        return (await asyncio.to_thread(self._encode, [self.query_prefix + query]))[0]

    async def close(self) -> None:
        """Nothing to release: the model is shared by every client in the process."""
