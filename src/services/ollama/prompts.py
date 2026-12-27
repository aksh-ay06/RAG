import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# What the system prompt tells the model to say when the excerpts hold no answer.
NO_ANSWER_MARKER = "NO_ANSWER"

# History may use this share of the space left for it and the excerpts.
HISTORY_SHARE = 0.25


def estimate_tokens(text: str) -> int:
    """An upper estimate, since Ollama has no endpoint to count tokens.

    English prose is above 4 characters per token, but formulas and tables are denser, and
    other scripts can need more than one token per character.
    """
    ascii_chars = sum(char.isascii() for char in text)
    return math.ceil(ascii_chars / 3) + 2 * (len(text) - ascii_chars)


def cut_to_tokens(text: str, max_tokens: int) -> str:
    """The longest start of ``text`` that fits."""
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens(text[:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low]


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

    def fit(
        self, query: str, chunks: List[Dict[str, Any]], history: Optional[List[Dict[str, str]]], max_tokens: int
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        """The chunks and history that fit in a prompt of ``max_tokens``.

        Keeps the newest history and the best-ranked chunks, whole. Only the best chunk is
        ever cut, when it is too long by itself.
        """
        available = max_tokens - estimate_tokens(self.create_rag_prompt(query, [], None))

        kept_history: List[Dict[str, str]] = []
        history_budget = int(available * HISTORY_SHARE)
        for message in reversed(history or []):
            history_budget -= estimate_tokens(message["content"]) + 10  # role label and heading
            if history_budget < 0:
                break
            kept_history.insert(0, message)
        available = max_tokens - estimate_tokens(self.create_rag_prompt(query, [], kept_history))

        kept_chunks: List[Dict[str, Any]] = []
        for chunk in chunks:
            text = chunk.get("chunk_text", chunk.get("content", ""))
            room = available - estimate_tokens(chunk.get("arxiv_id", "")) - 10  # citation line
            if estimate_tokens(text) > room:
                if kept_chunks:
                    break
                text = cut_to_tokens(text, max(room, 0))
                chunk = {**chunk, "chunk_text": text}
            kept_chunks.append(chunk)
            available = room - estimate_tokens(text)
        return kept_chunks, kept_history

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
