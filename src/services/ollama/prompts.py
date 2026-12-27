from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

# What the system prompt tells the model to say when the excerpts hold no answer.
NO_ANSWER_MARKER = "NO_ANSWER"


class RAGPromptBuilder:
    """Builder class for creating RAG prompts."""

    def __init__(self):
        """Initialize the prompt builder."""
        self.prompts_dir = Path(__file__).parent / "prompts"
        self.system_prompt = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        """Load the system prompt from the text file.

        Returns:
            System prompt string
        """
        prompt_file = self.prompts_dir / "rag_system.txt"
        if not prompt_file.exists():
            # Fallback to default prompt if file doesn't exist
            return (
                "You are an AI assistant specialized in answering questions about "
                "academic papers from arXiv. Base your answer STRICTLY on the provided "
                "paper excerpts."
            )
        return prompt_file.read_text().strip()

    def create_rag_prompt(
        self, query: str, chunks: List[Dict[str, Any]], history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """Create a RAG prompt with query and retrieved chunks.

        Args:
            query: User's question
            chunks: List of retrieved chunks with metadata from OpenSearch
            history: Optional list of prior conversation turns (role/content dicts)

        Returns:
            Formatted prompt string
        """
        prompt = f"{self.system_prompt}\n\n"

        if history:
            prompt += "### Conversation History:\n\n"
            for msg in history:
                role = "User" if msg["role"] == "user" else "Assistant"
                prompt += f"{role}: {msg['content']}\n"
            prompt += "\n"

        prompt += "### Context from Papers:\n\n"

        for i, chunk in enumerate(chunks, 1):
            # Get the actual chunk text
            chunk_text = chunk.get("chunk_text", chunk.get("content", ""))
            arxiv_id = chunk.get("arxiv_id", "")

            # Only include minimal metadata - just arxiv_id for citation
            prompt += f"[{i}. arXiv:{arxiv_id}]\n"
            prompt += f"{chunk_text}\n\n"

        prompt += f"### Question:\n{query}\n\n"
        prompt += (
            f"### Answer (cite sources as [arXiv:id], or reply {NO_ANSWER_MARKER} if the excerpts do not contain the answer):\n"
        )

        return prompt


@lru_cache(maxsize=1)
def get_prompt_builder() -> RAGPromptBuilder:
    """Return a cached singleton RAGPromptBuilder, avoiding repeated disk I/O."""
    return RAGPromptBuilder()
