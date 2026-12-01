"""Unified OpenSearch client supporting both simple BM25 and hybrid search."""

import logging
from typing import Any, Dict, List, Optional

from opensearchpy import OpenSearch
from opensearchpy.exceptions import NotFoundError
from src.config import Settings
from src.exceptions import SearchUnavailableError

from .index_config_hybrid import ARXIV_PAPERS_CHUNKS_MAPPING, HYBRID_RRF_PIPELINE
from .query_builder import QueryBuilder

logger = logging.getLogger(__name__)


class OpenSearchClient:
    """OpenSearch client supporting BM25 and hybrid search with native RRF."""

    def __init__(self, host: str, settings: Settings):
        self.host = host
        self.settings = settings
        self.index_name = f"{settings.opensearch.index_name}-{settings.opensearch.chunk_index_suffix}"

        use_ssl = settings.opensearch.use_ssl
        self.client = OpenSearch(
            hosts=[host],
            use_ssl=use_ssl,
            verify_certs=use_ssl,
            ssl_show_warn=use_ssl,
            timeout=settings.opensearch.timeout_seconds,
        )

        logger.info(f"OpenSearch client initialized with host: {host}")

    def health_check(self) -> bool:
        """Check if OpenSearch cluster is healthy."""
        try:
            health = self.client.cluster.health()
            return health["status"] in ["green", "yellow"]
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False

    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics for the hybrid index."""
        try:
            if not self.client.indices.exists(index=self.index_name):
                return {"index_name": self.index_name, "exists": False, "document_count": 0}

            stats_response = self.client.indices.stats(index=self.index_name)
            index_stats = stats_response["indices"][self.index_name]["total"]

            return {
                "index_name": self.index_name,
                "exists": True,
                "document_count": index_stats["docs"]["count"],
                "deleted_count": index_stats["docs"]["deleted"],
                "size_in_bytes": index_stats["store"]["size_in_bytes"],
            }

        except Exception as e:
            logger.error(f"Error getting index stats: {e}")
            return {"index_name": self.index_name, "exists": False, "document_count": 0, "error": str(e)}

    def setup_indices(self, force: bool = False) -> Dict[str, bool]:
        """Setup the hybrid search index and RRF pipeline."""
        results = {}
        results["hybrid_index"] = self._create_hybrid_index(force)
        results["rrf_pipeline"] = self._create_rrf_pipeline(force)
        return results

    def _create_hybrid_index(self, force: bool = False) -> bool:
        """Create hybrid index for all search types (BM25, vector, hybrid).

        :param force: If True, recreate index even if it exists
        :returns: True if created, False if already exists
        """
        try:
            if force and self.client.indices.exists(index=self.index_name):
                self.client.indices.delete(index=self.index_name)
                logger.info(f"Deleted existing hybrid index: {self.index_name}")

            if not self.client.indices.exists(index=self.index_name):
                self.client.indices.create(index=self.index_name, body=ARXIV_PAPERS_CHUNKS_MAPPING)
                logger.info(f"Created hybrid index: {self.index_name}")
                return True

            logger.info(f"Hybrid index already exists: {self.index_name}")
            return False

        except Exception as e:
            logger.error(f"Error creating hybrid index: {e}")
            raise

    def _create_rrf_pipeline(self, force: bool = False) -> bool:
        """Create RRF search pipeline for native hybrid search.

        :param force: If True, recreate pipeline even if it exists
        :returns: True if created, False if already exists
        """
        try:
            pipeline_id = HYBRID_RRF_PIPELINE["id"]

            if force:
                try:
                    self.client.ingest.get_pipeline(id=pipeline_id)
                    self.client.ingest.delete_pipeline(id=pipeline_id)
                    logger.info(f"Deleted existing RRF pipeline: {pipeline_id}")
                except NotFoundError:
                    pass

            try:
                self.client.ingest.get_pipeline(id=pipeline_id)
                logger.info(f"RRF pipeline already exists: {pipeline_id}")
                return False
            except NotFoundError:
                pass
            pipeline_body = {
                "description": HYBRID_RRF_PIPELINE["description"],
                "phase_results_processors": HYBRID_RRF_PIPELINE["phase_results_processors"],
            }

            self.client.transport.perform_request("PUT", f"/_search/pipeline/{pipeline_id}", body=pipeline_body)

            logger.info(f"Created RRF search pipeline: {pipeline_id}")
            return True

        except Exception as e:
            logger.error(f"Error creating RRF pipeline: {e}")
            raise

    def search_papers(
        self, query: str, size: int = 10, from_: int = 0, categories: Optional[List[str]] = None, latest: bool = True
    ) -> Dict[str, Any]:
        """BM25 search for papers."""
        return self._search_bm25_only(query=query, size=size, from_=from_, categories=categories, latest=latest)

    def search_chunks_vector(
        self, query_embedding: List[float], size: int = 10, categories: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Pure vector search on chunks.

        :param query_embedding: Query embedding vector
        :param size: Number of results
        :param categories: Optional category filter
        :returns: Search results
        """
        try:
            # Build filter
            filter_clause = []
            if categories:
                filter_clause.append({"terms": {"categories": categories}})

            search_body = {
                "size": size,
                "query": {"knn": {"embedding": {"vector": query_embedding, "k": size}}},
                "_source": {"excludes": ["embedding"]},
            }

            if filter_clause:
                search_body["query"] = {"bool": {"must": [search_body["query"]], "filter": filter_clause}}

            response = self.client.search(index=self.index_name, body=search_body)

            results = {"total": response["hits"]["total"]["value"], "hits": []}

            for hit in response["hits"]["hits"]:
                chunk = hit["_source"]
                chunk["score"] = hit["_score"]
                chunk["chunk_id"] = hit["_id"]
                results["hits"].append(chunk)

            return results

        except Exception as e:
            logger.error(f"Vector search error: {e}")
            return {"total": 0, "hits": []}

    def search_unified(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        size: int = 10,
        from_: int = 0,
        categories: Optional[List[str]] = None,
        latest: bool = False,
        use_hybrid: bool = True,
        min_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Unified search method supporting BM25, vector, and hybrid modes.

        :param query: Text query for search
        :param query_embedding: Optional embedding for vector/hybrid search
        :param size: Number of results to return
        :param from_: Offset for pagination
        :param categories: Optional category filter
        :param latest: Sort by date instead of relevance
        :param use_hybrid: If True and embedding provided, use hybrid search
        :param min_score: Minimum score threshold
        :returns: Search results
        :raises SearchUnavailableError: if the cluster cannot answer
        """
        try:
            # If no embedding provided or hybrid disabled, use BM25 only
            if not query_embedding or not use_hybrid:
                return self._search_bm25_only(query=query, size=size, from_=from_, categories=categories, latest=latest)

            # Use native OpenSearch hybrid search with RRF pipeline
            return self._search_hybrid_native(
                query=query,
                query_embedding=query_embedding,
                size=size,
                from_=from_,
                categories=categories,
                min_score=min_score,
            )

        except Exception as e:
            # Never report an outage as "no results": callers turn this into a 503.
            logger.exception("Unified search failed")
            raise SearchUnavailableError(f"Search failed: {e}") from e

    def _search_bm25_only(
        self, query: str, size: int, from_: int, categories: Optional[List[str]], latest: bool
    ) -> Dict[str, Any]:
        """Pure BM25 search implementation."""
        builder = QueryBuilder(
            query=query,
            size=size,
            from_=from_,
            categories=categories,
            latest_papers=latest,
            search_chunks=True,  # Enable chunk search mode
        )
        search_body = builder.build()

        response = self.client.search(index=self.index_name, body=search_body)

        results = {"total": response["hits"]["total"]["value"], "hits": []}

        for hit in response["hits"]["hits"]:
            chunk = hit["_source"]
            chunk["score"] = hit["_score"]
            chunk["chunk_id"] = hit["_id"]

            if "highlight" in hit:
                chunk["highlights"] = hit["highlight"]

            results["hits"].append(chunk)

        logger.info(f"BM25 search for '{query[:50]}...' returned {results['total']} results")
        return results

    def _search_hybrid_native(
        self,
        query: str,
        query_embedding: List[float],
        size: int,
        categories: Optional[List[str]],
        min_score: float,
        from_: int = 0,
    ) -> Dict[str, Any]:
        """Native OpenSearch hybrid search with RRF pipeline.

        Pagination uses the hybrid query's ``pagination_depth`` (OpenSearch >= 2.19):
        each subquery retrieves ``pagination_depth`` candidates, RRF fuses them, and
        ``from``/``size`` slice the fused ranking. OpenSearch requires the depth to be
        identical for every page of the same query, otherwise the fused ranking (and
        so page boundaries) shifts between requests. It is therefore a fixed setting,
        and results beyond it are not reachable.
        """
        candidate_depth = self.settings.opensearch.hybrid_pagination_depth
        if from_ >= candidate_depth:
            logger.info(f"Hybrid search offset {from_} is beyond pagination depth {candidate_depth}; returning no hits")
            return {"total": 0, "hits": []}

        builder = QueryBuilder(
            query=query, size=candidate_depth, from_=0, categories=categories, latest_papers=False, search_chunks=True
        )
        bm25_search_body = builder.build()

        bm25_query = bm25_search_body["query"]

        hybrid_query = {
            "hybrid": {
                "queries": [bm25_query, {"knn": {"embedding": {"vector": query_embedding, "k": candidate_depth}}}],
                "pagination_depth": candidate_depth,
            }
        }

        search_body = {
            "size": size,
            "from": from_,
            "query": hybrid_query,
            "_source": bm25_search_body["_source"],
            "highlight": bm25_search_body["highlight"],
        }

        # Execute search with RRF pipeline
        response = self.client.search(
            index=self.index_name, body=search_body, params={"search_pipeline": HYBRID_RRF_PIPELINE["id"]}
        )

        results = {"total": response["hits"]["total"]["value"], "hits": []}

        for hit in response["hits"]["hits"]:
            if hit["_score"] < min_score:
                continue

            chunk = hit["_source"]
            chunk["score"] = hit["_score"]
            chunk["chunk_id"] = hit["_id"]

            if "highlight" in hit:
                chunk["highlights"] = hit["highlight"]

            results["hits"].append(chunk)

        # Report total matches across all pages (as BM25 does), not the size of this
        # page, so clients can paginate. Capped at the depth that is actually reachable.
        # Note: min_score is applied per page above, so total is an upper bound when it is set.
        results["total"] = min(results["total"], candidate_depth)
        logger.info(
            f"Native hybrid search for '{query[:50]}...' returned {len(results['hits'])} hits "
            f"(from={from_}, total={results['total']})"
        )
        return results

    def search_chunks_hybrid(
        self,
        query: str,
        query_embedding: List[float],
        size: int = 10,
        categories: Optional[List[str]] = None,
        min_score: float = 0.0,
        from_: int = 0,
    ) -> Dict[str, Any]:
        """Hybrid search combining BM25 and vector similarity using native RRF."""
        return self._search_hybrid_native(
            query=query,
            query_embedding=query_embedding,
            size=size,
            from_=from_,
            categories=categories,
            min_score=min_score,
        )

    def index_chunk(self, chunk_data: Dict[str, Any], embedding: List[float]) -> bool:
        """Index a single chunk with its embedding.

        :param chunk_data: Chunk data dictionary
        :param embedding: Embedding vector
        :returns: True if successful
        """
        try:
            chunk_data["embedding"] = embedding

            response = self.client.index(index=self.index_name, body=chunk_data, refresh=True)

            return response["result"] in ["created", "updated"]

        except Exception as e:
            logger.error(f"Error indexing chunk: {e}")
            return False

    @staticmethod
    def chunk_doc_id(arxiv_id: str, chunk_index: int) -> str:
        """Deterministic document ID for a chunk.

        Derived from the chunk's identity rather than generated by OpenSearch, so
        re-indexing a paper overwrites its chunks instead of duplicating them. This
        makes indexing idempotent and safe to retry.
        """
        return f"{arxiv_id}:{chunk_index}"

    def bulk_index_chunks(self, chunks: List[Dict[str, Any]], refresh: bool = False) -> Dict[str, Any]:
        """Bulk index (create or overwrite) chunks with embeddings under deterministic IDs.

        :param chunks: List of dicts with 'chunk_data' (must include arxiv_id and
            chunk_index) and 'embedding'
        :param refresh: Refresh the index after this request. Prefer False and call
            ``refresh_index`` once after a batch: a refresh per request is expensive.
        :returns: {"success": int, "failed": int, "ids": [document IDs written]}
        """
        from opensearchpy import helpers

        actions = []
        for chunk in chunks:
            chunk_data = chunk["chunk_data"].copy()
            chunk_data["embedding"] = chunk["embedding"]
            actions.append(
                {
                    "_op_type": "index",  # create or overwrite
                    "_index": self.index_name,
                    "_id": self.chunk_doc_id(chunk_data["arxiv_id"], chunk_data["chunk_index"]),
                    "_source": chunk_data,
                }
            )

        # raise_on_error=False: report per-document failures instead of raising on the
        # first one, so callers can tell a partial write from a full one.
        # Transport-level errors (cluster unreachable) still raise.
        success, errors = helpers.bulk(self.client, actions, refresh=refresh, raise_on_error=False)
        if errors:
            logger.error(f"Bulk indexing: {len(errors)} chunk(s) failed, first error: {errors[0]}")

        logger.info(f"Bulk indexed {success} chunks, {len(errors)} failed")
        return {"success": success, "failed": len(errors), "ids": [action["_id"] for action in actions]}

    def delete_stale_paper_chunks(self, arxiv_id: str, keep_ids: List[str], refresh: bool = False) -> int:
        """Delete a paper's chunks whose document ID is not in ``keep_ids``.

        Called after a paper's new chunks are written, this removes chunks left over
        from an earlier, longer version of the paper and legacy chunks indexed under
        auto-generated IDs. Run it only after a fully successful write so a failure
        never leaves the paper missing from search.

        :returns: Number of chunks deleted
        :raises: on OpenSearch errors, so callers do not treat the paper as clean
        """
        # Chunks indexed before IDs were normalized carry a versioned arxiv_id
        # ("2401.00001v1"); match those too so they are replaced, not duplicated.
        same_paper = {
            "bool": {
                "should": [{"term": {"arxiv_id": arxiv_id}}, {"prefix": {"arxiv_id": f"{arxiv_id}v"}}],
                "minimum_should_match": 1,
            }
        }
        query: Dict[str, Any] = {"bool": {"filter": [same_paper]}}
        if keep_ids:
            query["bool"]["must_not"] = [{"ids": {"values": keep_ids}}]

        response = self.client.delete_by_query(
            index=self.index_name, body={"query": query}, refresh=refresh, conflicts="proceed"
        )
        deleted = response.get("deleted", 0)
        if deleted:
            logger.info(f"Deleted {deleted} stale chunks for paper {arxiv_id}")
        return deleted

    def refresh_index(self) -> None:
        """Make all writes so far visible to search. Call once per batch."""
        self.client.indices.refresh(index=self.index_name)

    def delete_paper_chunks(self, arxiv_id: str) -> bool:
        """Delete all chunks for a specific paper.

        :param arxiv_id: ArXiv ID of the paper
        :returns: True if deletion was successful
        """
        try:
            response = self.client.delete_by_query(
                index=self.index_name, body={"query": {"term": {"arxiv_id": arxiv_id}}}, refresh=True
            )

            deleted = response.get("deleted", 0)
            logger.info(f"Deleted {deleted} chunks for paper {arxiv_id}")
            return deleted > 0

        except Exception as e:
            logger.error(f"Error deleting chunks: {e}")
            return False

    def get_chunks_by_paper(self, arxiv_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific paper.

        :param arxiv_id: ArXiv ID of the paper
        :returns: List of chunks sorted by chunk_index
        """
        try:
            search_body = {
                "query": {"term": {"arxiv_id": arxiv_id}},
                "size": 1000,
                "sort": [{"chunk_index": "asc"}],
                "_source": {"excludes": ["embedding"]},
            }

            response = self.client.search(index=self.index_name, body=search_body)

            chunks = []
            for hit in response["hits"]["hits"]:
                chunk = hit["_source"]
                chunk["chunk_id"] = hit["_id"]
                chunks.append(chunk)

            return chunks

        except Exception as e:
            logger.error(f"Error getting chunks: {e}")
            return []