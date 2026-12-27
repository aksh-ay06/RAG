"""Unified OpenSearch client supporting both simple BM25 and hybrid search."""

import copy
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from opensearchpy import OpenSearch
from opensearchpy.exceptions import NotFoundError, RequestError
from src.auth import readable_groups
from src.config import Settings
from src.exceptions import SearchUnavailableError

from .index_config_hybrid import HYBRID_RRF_PIPELINE, chunks_index_mapping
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
            logger.exception(f"Health check failed: {e}")
            return False

    def get_index_stats(self) -> Dict[str, Any]:
        """Document counts for the index (summed over the physical indices behind the alias)."""
        try:
            if not self.client.indices.exists(index=self.index_name):
                return {"index_name": self.index_name, "exists": False, "document_count": 0}

            per_index = self.client.indices.stats(index=self.index_name)["indices"]
            totals = [stats["total"] for stats in per_index.values()]
            return {
                "index_name": self.index_name,
                "physical_indices": sorted(per_index),
                "exists": True,
                "document_count": sum(t["docs"]["count"] for t in totals),
                "deleted_count": sum(t["docs"]["deleted"] for t in totals),
                "size_in_bytes": sum(t["store"]["size_in_bytes"] for t in totals),
            }

        except Exception as e:
            logger.exception(f"Error getting index stats: {e}")
            return {"index_name": self.index_name, "exists": False, "document_count": 0, "error": str(e)}

    def setup_indices(self, force: bool = False) -> Dict[str, bool]:
        """Set up the chunk index (behind its alias) and the RRF pipeline.

        :param force: Replace the index with a new, empty one (atomic alias swap).
            To rebuild with data and no downtime, use the arxiv_reindex_all DAG.
        """
        if force:
            self.point_alias_at(self.create_physical_index())
            hybrid_index = True
        else:
            hybrid_index = self._create_hybrid_index()
            if not hybrid_index:
                self._warn_if_mapping_outdated()
        return {"hybrid_index": hybrid_index, "rrf_pipeline": self._create_rrf_pipeline(force)}

    # ------------------------------------------------------------------
    # Index lifecycle. ``index_name`` is an alias: reads and writes go through it,
    # while the data lives in a physical index ("<alias>-<suffix>") that can be
    # rebuilt side by side and swapped in atomically.
    # ------------------------------------------------------------------

    def _create_hybrid_index(self) -> bool:
        """Create the first physical index and its alias if neither exists.

        :returns: True if created, False if the index (or a legacy concrete index of
            the same name) already exists
        """
        if self.client.indices.exists(index=self.index_name):
            logger.info(f"Search index already exists: {self.index_name}")
            return False

        # A fixed name for the first index: API workers starting together all try
        # to create it, one wins, and the rest attach the alias to the same index.
        # (Timestamped names would give the alias several indices, which cannot
        # accept writes.)
        initial = f"{self.index_name}-v1"
        try:
            self.client.indices.create(index=initial, body=self._mapping())
            logger.info(f"Created search index {initial}")
        except RequestError as e:
            if "resource_already_exists" not in str(e):
                raise
        self.client.indices.update_aliases(body={"actions": [{"add": {"index": initial, "alias": self.index_name}}]})
        return True

    def _warn_if_mapping_outdated(self) -> None:
        """An index built before access control has no ``allowed_groups``, so every
        filtered search on it finds nothing or fails. Say so instead of looking empty."""
        mappings = self.client.indices.get_mapping(index=self.index_name)
        for name, body in mappings.items():
            if "allowed_groups" not in body["mappings"].get("properties", {}):
                logger.error(f"Index {name} predates access control: run arxiv_reindex_all with recreate_index")

    def create_physical_index(self) -> str:
        """Create a new, empty physical index (not yet behind the alias) and return its name."""
        name = f"{self.index_name}-{datetime.now(timezone.utc):%Y%m%d%H%M%S%f}"
        self.client.indices.create(index=name, body=self._mapping())
        logger.info(f"Created physical index {name}")
        return name

    def physical_indices(self) -> List[str]:
        """Physical indices currently behind the alias (empty if there is no alias)."""
        try:
            return sorted(self.client.indices.get_alias(name=self.index_name))
        except NotFoundError:
            return []

    def point_alias_at(self, new_index: str) -> None:
        """Atomically make the alias serve ``new_index``, then delete the indices it replaced.

        A legacy concrete index with the alias's own name (from before aliases were
        used) is removed in the same atomic update, so there is no moment without an
        index under that name.
        """
        previous = self.physical_indices()
        legacy_concrete = not previous and self.client.indices.exists(index=self.index_name)

        actions: List[Dict[str, Any]] = []
        if legacy_concrete:
            actions.append({"remove_index": {"index": self.index_name}})
        actions += [{"remove": {"index": index, "alias": self.index_name}} for index in previous if index != new_index]
        actions.append({"add": {"index": new_index, "alias": self.index_name}})
        self.client.indices.update_aliases(body={"actions": actions})
        logger.info(f"Alias {self.index_name} now serves {new_index}")

        for index in previous:
            if index == new_index:
                continue
            try:
                self.client.indices.delete(index=index)
                logger.info(f"Deleted replaced index {index}")
            except Exception as e:
                logger.warning(f"Could not delete replaced index {index}: {e}; delete it manually")

    def delete_physical_index(self, name: str) -> None:
        """Delete a physical index that is not behind the alias (e.g. an aborted rebuild)."""
        if name in self.physical_indices():
            raise ValueError(f"Refusing to delete {name}: it is serving searches")
        self.client.indices.delete(index=name)

    def for_index(self, name: str) -> "OpenSearchClient":
        """A client that reads and writes one physical index directly (for rebuilds)."""
        clone = copy.copy(self)
        clone.index_name = name
        return clone

    def _mapping(self) -> Dict[str, Any]:
        return chunks_index_mapping(
            dimension=self.settings.opensearch.vector_dimension, space_type=self.settings.opensearch.vector_space_type
        )

    def _create_rrf_pipeline(self, force: bool = False) -> bool:
        """Create the RRF search pipeline used by native hybrid search.

        Search pipelines live under ``/_search/pipeline`` (not the ingest-pipeline
        API). PUT creates or replaces, so ``force`` simply rewrites it.

        :returns: True if created or replaced, False if it already existed
        """
        pipeline_id = HYBRID_RRF_PIPELINE["id"]
        path = f"/_search/pipeline/{pipeline_id}"

        if not force:
            try:
                self.client.transport.perform_request("GET", path)
                logger.info(f"RRF pipeline already exists: {pipeline_id}")
                return False
            except NotFoundError:
                pass

        body = {
            "description": HYBRID_RRF_PIPELINE["description"],
            "phase_results_processors": HYBRID_RRF_PIPELINE["phase_results_processors"],
        }
        self.client.transport.perform_request("PUT", path, body=body)
        logger.info(f"Created RRF search pipeline: {pipeline_id}")
        return True

    def search_papers(
        self,
        query: str,
        size: int = 10,
        from_: int = 0,
        categories: Optional[List[str]] = None,
        latest: bool = False,
        groups: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """BM25 search, by relevance unless ``latest``. ``groups`` as in ``search_unified``."""
        return self._search_bm25_only(
            query=query, size=size, from_=from_, categories=categories, latest=latest, groups=readable_groups(groups)
        )

    def search_chunks_vector(
        self,
        query_embedding: List[float],
        size: int = 10,
        categories: Optional[List[str]] = None,
        groups: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Vector search only. ``groups`` as in ``search_unified``."""
        filters = QueryBuilder(query="", categories=categories, groups=readable_groups(groups)).build_filters()
        body = {
            "size": size,
            "query": {
                "knn": {"embedding": {"vector": query_embedding, "k": size, "filter": {"bool": {"filter": filters}}}}
            },
            "_source": {"excludes": ["embedding"]},
        }
        try:
            response = self.client.search(index=self.index_name, body=body)
        except Exception as e:
            raise SearchUnavailableError(f"Vector search failed: {e}") from e
        return {"total": response["hits"]["total"]["value"], "hits": [self._hit_to_chunk(hit) for hit in response["hits"]["hits"]]}

    def search_chunks_hybrid(
        self,
        query: str,
        query_embedding: List[float],
        size: int = 10,
        categories: Optional[List[str]] = None,
        min_score: float = 0.0,
        from_: int = 0,
        groups: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Hybrid search. ``groups`` as in ``search_unified``."""
        return self._search_hybrid_native(
            query=query,
            query_embedding=query_embedding,
            size=size,
            from_=from_,
            categories=categories,
            min_score=min_score,
            groups=readable_groups(groups),
        )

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
        groups: Optional[Iterable[str]] = None,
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
        :param groups: The caller's groups. Only documents readable by one of them, or
            by "public", are searched; omitting it searches public documents only.
        :returns: Search results
        :raises SearchUnavailableError: if the cluster cannot answer
        """
        groups = readable_groups(groups)
        try:
            # If no embedding provided or hybrid disabled, use BM25 only
            if not query_embedding or not use_hybrid:
                return self._search_bm25_only(
                    query=query, size=size, from_=from_, categories=categories, latest=latest, min_score=min_score, groups=groups
                )

            # Use native OpenSearch hybrid search with RRF pipeline
            return self._search_hybrid_native(
                query=query,
                query_embedding=query_embedding,
                size=size,
                from_=from_,
                categories=categories,
                min_score=min_score,
                groups=groups,
            )

        except Exception as e:
            # Never report an outage as "no results": callers turn this into a 503.
            logger.exception("Unified search failed")
            raise SearchUnavailableError(f"Search failed: {e}") from e

    def _search_bm25_only(
        self,
        query: str,
        size: int,
        from_: int,
        categories: Optional[List[str]],
        latest: bool,
        groups: List[str],
        min_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Pure BM25 search. ``min_score`` is applied by OpenSearch, so it filters
        both the hits and the reported total."""
        search_body = QueryBuilder(
            query=query, size=size, from_=from_, categories=categories, latest_papers=latest, search_chunks=True, groups=groups
        ).build()
        if min_score > 0:
            search_body["min_score"] = min_score

        response = self.client.search(index=self.index_name, body=search_body)
        results = {"total": response["hits"]["total"]["value"], "hits": [self._hit_to_chunk(hit) for hit in response["hits"]["hits"]]}
        logger.info(f"BM25 search for '{query[:50]}...' returned {results['total']} results")
        return results

    @staticmethod
    def _hit_to_chunk(hit: Dict[str, Any]) -> Dict[str, Any]:
        chunk = hit["_source"]
        chunk["score"] = hit["_score"]
        chunk["chunk_id"] = hit["_id"]
        if "highlight" in hit:
            chunk["highlights"] = hit["highlight"]
        return chunk

    def _search_hybrid_native(
        self,
        query: str,
        query_embedding: List[float],
        size: int,
        categories: Optional[List[str]],
        min_score: float,
        groups: List[str],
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
            query=query, size=candidate_depth, from_=0, categories=categories, latest_papers=False, search_chunks=True, groups=groups
        )
        bm25_search_body = builder.build()

        bm25_query = bm25_search_body["query"]

        # The two halves are independent searches, so each needs the filters: a filter
        # on the BM25 half alone lets the vector half return anything.
        knn = {"vector": query_embedding, "k": candidate_depth, "filter": {"bool": {"filter": builder.build_filters()}}}

        hybrid_query = {
            "hybrid": {
                "queries": [bm25_query, {"knn": {"embedding": knn}}],
                "pagination_depth": candidate_depth,
            }
        }

        # With a min_score, the fused scores of every reachable result are needed to
        # know how many pass the threshold, so fetch them all (at most the pagination
        # depth) and filter and slice here. Otherwise let OpenSearch paginate.
        filter_locally = min_score > 0
        search_body = {
            "size": candidate_depth if filter_locally else size,
            "from": 0 if filter_locally else from_,
            "query": hybrid_query,
            "_source": bm25_search_body["_source"],
            "highlight": bm25_search_body["highlight"],
        }

        response = self.client.search(
            index=self.index_name, body=search_body, params={"search_pipeline": HYBRID_RRF_PIPELINE["id"]}
        )
        hits = response["hits"]["hits"]

        if filter_locally:
            passing = [hit for hit in hits if hit["_score"] >= min_score]
            total = len(passing)
            page = passing[from_ : from_ + size]
        else:
            # Total matches across all pages (as BM25 reports), capped at the depth
            # that is actually reachable.
            total = min(response["hits"]["total"]["value"], candidate_depth)
            page = hits

        results = {"total": total, "hits": [self._hit_to_chunk(hit) for hit in page]}
        logger.info(
            f"Native hybrid search for '{query[:50]}...' returned {len(results['hits'])} hits "
            f"(from={from_}, total={results['total']}, min_score={min_score})"
        )
        return results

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
            logger.exception(f"Error indexing chunk: {e}")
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

    def set_paper_groups(self, arxiv_id: str, groups: List[str]) -> int:
        """Change who can read a paper's chunks, effective when this returns.

        :returns: Number of chunks updated
        :raises: on any error or write conflict, so a failed revocation is never silent
        """
        self.refresh_index()  # update_by_query only sees refreshed chunks
        response = self.client.update_by_query(
            index=self.index_name,
            body={
                "query": {"term": {"arxiv_id": arxiv_id}},
                "script": {"source": "ctx._source.allowed_groups = params.groups", "params": {"groups": groups}},
            },
            refresh=True,
        )
        if response.get("failures"):
            raise RuntimeError(f"Access change for {arxiv_id} was only partly applied: {response['failures'][:3]}")
        return response.get("updated", 0)

    def delete_stale_paper_chunks(self, arxiv_id: str, keep_ids: List[str], refresh: bool = False) -> int:
        """Delete a paper's chunks whose document ID is not in ``keep_ids``."""
        return self.delete_stale_chunks([arxiv_id], keep_ids, refresh)

    def delete_stale_chunks(self, arxiv_ids: List[str], keep_ids: List[str], refresh: bool = False) -> int:
        """Delete these papers' chunks whose document ID is not in ``keep_ids``.

        Called after a paper's new chunks are written, this removes chunks left over
        from an earlier, longer version of the paper and legacy chunks indexed under
        auto-generated IDs. Run it only after a fully successful write so a failure
        never leaves the paper missing from search.

        :returns: Number of chunks deleted
        :raises: on OpenSearch errors, so callers do not treat the paper as clean
        """
        # Chunks indexed before IDs were normalized carry a versioned arxiv_id
        # ("2401.00001v1"); match those too so they are replaced, not duplicated.
        same_papers = {
            "bool": {
                "should": [{"terms": {"arxiv_id": arxiv_ids}}] + [{"prefix": {"arxiv_id": f"{i}v"}} for i in arxiv_ids],
                "minimum_should_match": 1,
            }
        }
        query: Dict[str, Any] = {"bool": {"filter": [same_papers]}}
        if keep_ids:
            query["bool"]["must_not"] = [{"ids": {"values": keep_ids}}]

        response = self.client.delete_by_query(
            index=self.index_name, body={"query": query}, refresh=refresh, conflicts="proceed"
        )
        deleted = response.get("deleted", 0)
        if deleted:
            logger.info(f"Deleted {deleted} stale chunks for {len(arxiv_ids)} paper(s)")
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
            logger.exception(f"Error deleting chunks: {e}")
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
            logger.exception(f"Error getting chunks: {e}")
            return []