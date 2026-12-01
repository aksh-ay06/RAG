# arXiv RAG: Research Paper Q&A

A retrieval-augmented generation system over arXiv cs.AI papers. A daily pipeline ingests new papers and their PDFs; a FastAPI service answers questions about them with hybrid search and a local LLM, including multi-turn follow-ups. No OpenAI key and no per-token billing.

**Python 3.12 · FastAPI · OpenSearch · PostgreSQL · Airflow · Ollama · Redis · Docling · Langfuse · Docker Compose · 222 tests**

---

## Problem

Hundreds of cs.AI papers appear every week. Abstracts don't answer questions like *"how do the attention mechanisms in these papers differ?"*, and cloud chat tools need manual copy-pasting and forget context. This system keeps a searchable, always-current corpus and answers grounded questions with citations, locally.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (Airflow, weekdays)"]
        AX[arXiv API] -->|rolling window + revisions| PG[(PostgreSQL<br/>source of truth)]
        PG -->|PDF backlog| DC[Docling parser]
        DC --> PG
        PG -->|version watermark| IX[Chunk + embed<br/>Jina v3]
        IX -->|idempotent upsert| OS[(OpenSearch<br/>BM25 + k-NN, behind alias)]
    end

    subgraph Serving["Serving (FastAPI)"]
        UI[Gradio UI] --> API[FastAPI /ask, /stream]
        API --> RC[(Redis cache)]
        API --> RS[(Redis state<br/>sessions)]
        API -->|hybrid search, RRF| OS
        API --> LLM[Ollama LLM]
        API -.traces.-> LF[Langfuse]
    end
```

PostgreSQL is the system of record. The OpenSearch index is derived data and can be rebuilt from it at any time without downtime.

## Engineering Highlights

**Retrieval quality**
- Hybrid search: BM25 and k-NN fused with Reciprocal Rank Fusion, which catches both exact terminology and paraphrases without hand-tuned weights.
- Structure-aware chunking: Docling extracts sections, and chunks follow section boundaries (600 words, 100 overlap) instead of arbitrary character windows.

**Data pipeline correctness**
- Idempotent indexing: chunks get deterministic IDs (`arxiv_id:chunk_index`), and stale chunks are removed only after the new ones are fully written. Retries never duplicate, and failures never drop a paper from search.
- Change tracking with a row version counter, not timestamps: two writes within one clock tick, or a clock moving backwards, cannot hide an update from the indexer.
- Complete ingestion: an overlapping rolling window re-scans recent days, because arXiv publishes late submissions a day later. A second query sorted by last-updated date catches revisions of older papers. The writes are idempotent, so overlap costs API calls, not re-processing.
- Per-paper transactions, and a PDF retry budget that separates permanent failures (over page limits) from transient ones.
- Zero-downtime rebuilds: a new index is built next to the live one, then an atomic alias swap. Papers that changed mid-rebuild are re-queued automatically. A single-slot Airflow pool keeps one writer on the index at a time.
- Schema managed by Alembic, run as a one-shot service before anything else starts, serialized with a Postgres advisory lock.

**Resilience**
- Outages are reported, never disguised: search or LLM failures return `503`, not a fake "no relevant results".
- Optional dependencies fail open. Redis has sub-second timeouts and a circuit breaker; without a Jina key, search degrades to BM25; Langfuse failures never affect requests.
- Blocking I/O (OpenSearch, Docling) runs off the event loop, and health checks run concurrently with per-check timeouts.
- The answer cache is invalidated when the corpus changes (a generation counter in the cache key). Sessions live in a separate Redis instance that never evicts.

## Testing

```bash
uv run pytest          # 222 tests, about 20 s, no running services needed
```

External systems are replaced by fakes at their boundaries: SQLite for Postgres, in-memory models of OpenSearch's bulk and alias APIs, and `httpx.MockTransport` for arXiv and Ollama. Coverage includes:

- **Fault injection:** search or LLM down returns 503; Redis failing trips the breaker; a truncated LLM stream is never cached; a hung dependency is reported within the health-check timeout.
- **Data correctness:** re-indexing is idempotent; a paper edited mid-rebuild is re-queued; a timestamp collision is still detected; migrations work on fresh, legacy and partially migrated schemas.
- **Units:** chunking, query building, pagination, rate limiting, ID parsing.

## Performance

| Metric | Value |
|---|---|
| Query embedding | ~370 ms (Jina API round trip) |
| Hybrid search | ~72 ms (BM25 + k-NN via RRF) |
| Cached response | ~390 ms (145x faster than a full LLM call) |
| LLM generation (Llama 3.2 1B, Ollama on CPU) | ~51 s |
| PDF parsing (Docling on GPU) | 7-35 s per paper |

Retrieval and embedding take under 500 ms combined. Generation dominates because Ollama runs on CPU inside Docker; enabling GPU passthrough is the single biggest latency win (see below).

## Quick Start

Requires Docker and a free [Jina AI](https://jina.ai/) API key.

```bash
git clone https://github.com/aksh-ay06/RAG.git && cd RAG
cp .env.example .env              # set JINA_API_KEY and the two Langfuse secrets
docker compose up --build -d      # migrations run first, then 12 services start
docker exec rag-ollama ollama pull llama3.2:1b
uv run python gradio_launcher.py  # chat UI at http://localhost:7861
```

`make start`, `make migrate` and `make test` wrap the same commands on macOS and Linux.

| Service | URL |
|---|---|
| Chat UI | http://localhost:7861 |
| API docs | http://localhost:8000/docs |
| Health | http://localhost:8000/api/v1/health |
| Airflow | http://localhost:8080 |
| Langfuse | http://localhost:3000 |

**Operations:** trigger `arxiv_reindex_all` in Airflow to rebuild the index from Postgres (add `recreate_index` for mapping changes). The daily report shows ingestion and backlog sizes, and warns when the PDF backlog outgrows `ARXIV__MAX_PDFS_PER_RUN`.

## Project Layout

```
src/
  routers/        /ask, /stream, /hybrid-search, /health
  services/       rag (pipeline), opensearch, cache, arxiv, pdf_parser,
                  indexing, embeddings, ollama, langfuse
  repositories/   paper persistence (caller owns transactions)
  models/, schemas/, config.py
airflow/dags/     daily ingestion DAG, manual index-rebuild DAG
migrations/       Alembic schema and data migrations
tests/            unit, integration and fault-injection tests
```

## What I'd Improve Next

- **Evaluation harness:** RAGAS against a small golden set, to compare chunking, retrieval and prompt changes with numbers instead of impressions.
- **Reranking:** a cross-encoder over the top 20 fused candidates before generation.
- **Query expansion:** HyDE (embedding a hypothetical answer) to improve recall on dense technical text.
- **GPU inference:** NVIDIA runtime for the Ollama container, which would cut generation from ~51 s to an expected ~2 s.
- **Accounts:** authentication, so conversations persist across devices and page reloads.
