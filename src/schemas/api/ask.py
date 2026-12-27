from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """Request model for RAG question answering."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What are transformers in machine learning?",
                "top_k": 3,
                "use_hybrid": True,
                "model": "llama3.2:1b",
                "categories": ["cs.AI", "cs.LG"],
            }
        }
    )

    query: str = Field(..., description="User's question", min_length=1, max_length=1000)
    top_k: int = Field(3, description="Number of top chunks to retrieve", ge=1, le=10)
    use_hybrid: bool = Field(True, description="Use hybrid search (BM25 + vector)")
    model: Optional[str] = Field(
        None, description="Ollama model to use: OLLAMA_MODEL by default, or one of OLLAMA_ALLOWED_MODELS"
    )
    categories: Optional[List[str]] = Field(None, description="Filter by arXiv categories")
    # No separators allowed: the ID becomes part of a Redis key.
    session_id: Optional[str] = Field(
        None, description="Session ID for multi-turn dialogue. Omit for single-turn.", pattern=r"^[A-Za-z0-9_-]{1,128}$"
    )


class AskResponse(BaseModel):
    """Response model for RAG question answering."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What are transformers in machine learning?",
                "answer": "Transformers are a neural network architecture...",
                "sources": ["https://arxiv.org/pdf/1706.03762.pdf", "https://arxiv.org/pdf/1810.04805.pdf"],
                "chunks_used": 3,
                "search_mode": "hybrid",
            }
        }
    )

    query: str = Field(..., description="Original user question")
    answer: str = Field(..., description="Generated answer from LLM")
    sources: List[str] = Field(..., description="PDF URLs of source papers")
    chunks_used: int = Field(..., description="Number of chunks used for generation")
    search_mode: str = Field(..., description="Search mode used: bm25 or hybrid")
    answered: bool = Field(True, description="False when the readable papers do not contain an answer")
    no_answer_reason: Optional[str] = Field(
        None,
        description="Why there is no answer: no_match (search found nothing), low_relevance (nothing found "
        "addresses the question), model_declined (the model found no answer in the excerpts) or "
        "unsupported_citation (the model cited a paper it was not shown)",
    )
    cached: bool = Field(False, description="Whether the response was served from cache")
    session_id: Optional[str] = Field(None, description="Session ID to pass in subsequent requests.")
