import asyncio
import logging
from typing import Any, Dict, List, Optional

from src.config import Settings

logger = logging.getLogger(__name__)

SECTION_MARKER = "\n\nSection: "


def passage_text(chunk: Dict[str, Any]) -> str:
    """What the reranker reads: the title and the chunk's own content.

    Section chunks start with the paper's abstract. The model only reads 512 tokens, so
    with the abstract in front it would score every chunk of a paper almost alike.
    """
    text = chunk.get("chunk_text") or ""
    title = chunk.get("title") or ""
    header, marker, body = text.partition(SECTION_MARKER)
    if marker and "\n\nAbstract: " in header:
        text = body
    return text if text.startswith(title) else f"{title}\n{text}"


class Reranker:
    """Cross-encoder that scores how well a passage answers a question."""

    def __init__(self, model: str, candidates: int, min_relevance: float):
        # Imported here: it pulls in torch, which is not needed when reranking is off.
        import torch
        from sentence_transformers import CrossEncoder

        self.candidates = candidates
        self.min_relevance = min_relevance
        # Identity: keep raw logits. A sigmoid squashes the range the threshold needs.
        self._model = CrossEncoder(model, max_length=512, device="cpu", activation_fn=torch.nn.Identity())

    def score(self, question: str, passages: List[str]) -> List[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.predict([(question, p) for p in passages], show_progress_bar=False)]

    async def rerank(self, questions: List[str], chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunks ordered by ``relevance`` (added to each), their best score over ``questions``."""
        passages = [passage_text(chunk) for chunk in chunks]

        def run() -> List[List[float]]:
            return [self.score(question, passages) for question in questions]

        per_question = await asyncio.to_thread(run)
        scored = [{**chunk, "relevance": max(scores)} for chunk, scores in zip(chunks, zip(*per_question))]
        return sorted(scored, key=lambda chunk: chunk["relevance"], reverse=True)


def make_reranker(settings: Settings) -> Optional[Reranker]:
    """None when disabled or when the model cannot be loaded: answers then use search order,
    and only the LLM's own instructions stop it from answering without evidence."""
    config = settings.reranker
    if not config.enabled:
        return None
    try:
        return Reranker(config.model, config.candidates, config.min_relevance)
    except Exception:
        logger.exception("Reranker unavailable: serving search order, without the relevance check")
        return None
