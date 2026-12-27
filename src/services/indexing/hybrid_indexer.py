import asyncio
import logging
from typing import Any, Dict, List

from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

from .text_chunker import TextChunker

logger = logging.getLogger(__name__)

def _paper_stats(chunks_created: int = 0, chunks_indexed: int = 0, embeddings: int = 0, errors: int = 0, deleted: int = 0):
    return {
        "chunks_created": chunks_created,
        "chunks_indexed": chunks_indexed,
        "embeddings_generated": embeddings,
        "errors": errors,
        "stale_chunks_deleted": deleted,
    }


class HybridIndexingService:
    """Service for indexing papers with chunking and embeddings for hybrid search.

    Orchestrates the process of:
    1. Chunking papers into overlapping segments
    2. Generating embeddings for each chunk
    3. Writing chunks to OpenSearch under deterministic IDs (create or overwrite)
    4. Deleting chunks left over from a previous version of the paper

    Indexing a paper is idempotent: running it any number of times leaves exactly
    the paper's current chunks in the index. Nothing is deleted until the new
    chunks are fully written, so a failure (e.g. the embeddings API being down)
    leaves the previously indexed version searchable instead of removing it.
    """

    def __init__(self, chunker: TextChunker, embeddings_client: JinaEmbeddingsClient, opensearch_client: OpenSearchClient):
        """Initialize hybrid indexing service.

        :param chunker: Text chunking service
        :param embeddings_client: Embeddings generation client
        :param opensearch_client: OpenSearch client
        """
        self.chunker = chunker
        self.embeddings_client = embeddings_client
        self.opensearch_client = opensearch_client

        logger.info("Hybrid indexing service initialized")

    async def index_paper(self, paper_data: Dict) -> Dict[str, int]:
        """Index a single paper with chunking and embeddings.

        :param paper_data: Paper data from database
        :returns: Indexing statistics. ``errors == 0`` means the index now holds
            exactly this version of the paper.
        """
        arxiv_id = paper_data.get("arxiv_id")
        paper_id = str(paper_data.get("id", ""))

        if not arxiv_id:
            logger.error("Paper missing arxiv_id")
            return _paper_stats(errors=1)

        try:
            # Step 1: Chunk the paper using hybrid section-based approach
            chunks = self.chunker.chunk_paper(
                title=paper_data.get("title", ""),
                abstract=paper_data.get("abstract", ""),
                full_text=paper_data.get("raw_text", paper_data.get("full_text", "")),
                arxiv_id=arxiv_id,
                paper_id=paper_id,
                sections=paper_data.get("sections"),
            )

            if not chunks:
                # Deliberately not clearing existing chunks: an empty result is more
                # likely a parsing problem than a paper that should vanish from search.
                logger.warning(f"No chunks created for paper {arxiv_id}; leaving any existing chunks in place")
                return _paper_stats()

            # Chunk IDs are derived from chunk_index, so indices must be unique
            # within a paper or one chunk would silently overwrite another.
            indices = [chunk.metadata.chunk_index for chunk in chunks]
            if len(set(indices)) != len(indices):
                logger.error(f"Duplicate chunk_index values for paper {arxiv_id}: {indices}")
                return _paper_stats(chunks_created=len(chunks), errors=1)

            logger.info(f"Created {len(chunks)} chunks for paper {arxiv_id}")

            # Step 2: Generate embeddings for chunks
            chunk_texts = [chunk.text for chunk in chunks]
            embeddings = await self.embeddings_client.embed_passages(
                texts=chunk_texts,
                batch_size=50,  # Process in batches
            )

            if len(embeddings) != len(chunks):
                logger.error(f"Embedding count mismatch: {len(embeddings)} != {len(chunks)}")
                return _paper_stats(chunks_created=len(chunks), embeddings=len(embeddings), errors=1)

            # Step 3: Write chunks (create or overwrite under deterministic IDs)
            chunks_with_embeddings = [
                {"chunk_data": self._chunk_document(chunk, paper_data, self.embeddings_client.model), "embedding": embedding}
                for chunk, embedding in zip(chunks, embeddings)
            ]
            results = self.opensearch_client.bulk_index_chunks(chunks_with_embeddings)

            if results["failed"]:
                # Partial write: keep old chunks; the paper stays pending and is retried.
                logger.error(f"Indexed paper {arxiv_id} partially: {results['failed']} chunks failed")
                return _paper_stats(len(chunks), results["success"], len(embeddings), errors=results["failed"])

            # Step 4: Remove chunks from earlier versions of this paper
            deleted = self.opensearch_client.delete_stale_paper_chunks(arxiv_id, keep_ids=results["ids"])

            logger.info(f"Indexed paper {arxiv_id}: {results['success']} chunks written, {deleted} stale removed")
            return _paper_stats(len(chunks), results["success"], len(embeddings), errors=0, deleted=deleted)

        except Exception:
            logger.exception(f"Error indexing paper {arxiv_id}")
            return _paper_stats(errors=1)

    async def index_papers(self, papers: List[Dict]) -> Dict[str, Dict[str, int]]:
        """Index papers with one embedding call, one bulk write and one cleanup in total.

        If the batch fails, its papers are indexed one at a time instead, so one bad
        paper cannot hold back the others.

        :returns: Statistics per arxiv_id, as ``index_paper`` returns them. Stale chunks
            are deleted for the whole batch at once and counted on its first paper.
        """
        try:
            return await self._index_batch(papers)
        except Exception as e:
            logger.warning(f"Batch of {len(papers)} papers failed ({type(e).__name__}: {e}); indexing them one at a time")
            return {paper["arxiv_id"]: await self.index_paper(paper) for paper in papers}

    async def _index_batch(self, papers: List[Dict]) -> Dict[str, Dict[str, int]]:
        chunked = []
        for paper in papers:
            for chunk in self.chunker.chunk_paper(
                title=paper.get("title", ""),
                abstract=paper.get("abstract", ""),
                full_text=paper.get("raw_text", ""),
                arxiv_id=paper["arxiv_id"],
                paper_id=str(paper.get("id", "")),
                sections=paper.get("sections"),
            ):
                chunked.append((paper, chunk))

        stats = {paper["arxiv_id"]: _paper_stats() for paper in papers}
        if not chunked:
            return stats

        embeddings = await self.embeddings_client.embed_passages(texts=[chunk.text for _, chunk in chunked], batch_size=50)
        if len(embeddings) != len(chunked):
            raise ValueError(f"Embedding count mismatch: {len(embeddings)} != {len(chunked)}")

        results = await asyncio.to_thread(
            self.opensearch_client.bulk_index_chunks,
            [
                {"chunk_data": self._chunk_document(chunk, paper, self.embeddings_client.model), "embedding": embedding}
                for (paper, chunk), embedding in zip(chunked, embeddings)
            ],
        )
        if results["failed"] or len(set(results["ids"])) != len(results["ids"]):
            raise ValueError(f"{results['failed']} chunks failed to index, or chunk IDs were not unique")

        for paper, _ in chunked:
            for key in ("chunks_created", "chunks_indexed", "embeddings_generated"):
                stats[paper["arxiv_id"]][key] += 1
        written = list(dict.fromkeys(paper["arxiv_id"] for paper, _ in chunked))
        deleted = await asyncio.to_thread(self.opensearch_client.delete_stale_chunks, written, results["ids"])
        stats[written[0]]["stale_chunks_deleted"] = deleted
        return stats

    @staticmethod
    def _chunk_document(chunk, paper_data: Dict, embedding_model: str) -> Dict[str, Any]:
        """Build the OpenSearch document for a chunk, with denormalized paper metadata."""
        authors = paper_data.get("authors", "")
        return {
            "arxiv_id": chunk.arxiv_id,
            "paper_id": chunk.paper_id,
            "chunk_index": chunk.metadata.chunk_index,
            "chunk_text": chunk.text,
            "chunk_word_count": chunk.metadata.word_count,
            "start_char": chunk.metadata.start_char,
            "end_char": chunk.metadata.end_char,
            "section_title": chunk.metadata.section_title,
            "embedding_model": embedding_model,
            # Denormalized paper metadata for efficient search
            "title": paper_data.get("title", ""),
            "authors": ", ".join(authors) if isinstance(authors, list) else authors,
            "abstract": paper_data.get("abstract", ""),
            "categories": paper_data.get("categories", []),
            # Missing means unreadable, not public: a caller that forgets it must not leak.
            "allowed_groups": paper_data.get("allowed_groups") or [],
            "published_date": paper_data.get("published_date"),
        }

    async def index_papers_batch(self, papers: List[Dict]) -> Dict[str, int]:
        """Index multiple papers, then refresh the index once.

        Safe to re-run: each paper's chunks are overwritten in place.

        :param papers: List of paper data
        :returns: Aggregated statistics
        """
        total_stats = {
            "papers_processed": 0,
            "total_chunks_created": 0,
            "total_chunks_indexed": 0,
            "total_embeddings_generated": 0,
            "total_errors": 0,
            "total_stale_chunks_deleted": 0,
        }

        for paper in papers:
            stats = await self.index_paper(paper)

            total_stats["papers_processed"] += 1
            total_stats["total_chunks_created"] += stats["chunks_created"]
            total_stats["total_chunks_indexed"] += stats["chunks_indexed"]
            total_stats["total_embeddings_generated"] += stats["embeddings_generated"]
            total_stats["total_errors"] += stats["errors"]
            total_stats["total_stale_chunks_deleted"] += stats["stale_chunks_deleted"]

        self.refresh_index()

        logger.info(
            f"Batch indexing complete: {total_stats['papers_processed']} papers, "
            f"{total_stats['total_chunks_indexed']} chunks indexed"
        )

        return total_stats

    async def reindex_paper(self, arxiv_id: str, paper_data: Dict) -> Dict[str, int]:
        """Reindex a paper. Equivalent to ``index_paper``, which is idempotent and
        removes chunks from the previous version only after the new ones are written.
        """
        return await self.index_paper({**paper_data, "arxiv_id": arxiv_id})

    def refresh_index(self) -> None:
        """Make all writes visible to search. Failures are logged, not raised: the
        data is already durable and OpenSearch refreshes periodically on its own."""
        try:
            self.opensearch_client.refresh_index()
        except Exception:
            logger.exception("Index refresh failed; writes will become visible on the next automatic refresh")
