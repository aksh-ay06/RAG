# arXiv RAG

Question answering over arXiv cs.AI papers. A daily pipeline ingests new papers and their PDFs, and a FastAPI service answers questions about them using hybrid search and a local LLM, including follow-up questions. It doesn't need an OpenAI key.

Python 3.12, FastAPI, OpenSearch, PostgreSQL, Airflow, Ollama, Redis, Docling, Langfuse and Docker Compose. 222 tests.

## Why

Hundreds of cs.AI papers come out every week. Abstracts don't answer questions like *how do the attention mechanisms in these papers differ?*, and general chat tools need the papers pasted in by hand. I wanted a local system that keeps an up-to-date, searchable corpus and answers questions with citations.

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

PostgreSQL is the source of truth. The OpenSearch index is built from it and can be rebuilt at any time without downtime.

## How it works

Search combines BM25 and k-NN with reciprocal rank fusion, so it finds both exact terms and paraphrases without weights to tune. Docling extracts each paper's sections, and chunks follow section boundaries (600 words with a 100-word overlap).

Indexing can be rerun safely. Chunks have deterministic IDs (`arxiv_id:chunk_index`), and old chunks are deleted only after the new ones are written, so a retry never duplicates a paper and a failure never removes one from search. Changes are tracked with a row version counter instead of timestamps, since two writes in the same clock tick, or a clock going backwards, could hide an update.

Each run re-scans the last few days, because arXiv sometimes publishes late submissions a day later, and a second query picks up revisions of older papers. Each paper is written in its own transaction, and PDF failures are split into permanent ones (such as going over the page limit) and ones worth retrying.

A full rebuild creates a new index next to the live one and then swaps an alias, and papers that change during the rebuild are queued again. An Airflow pool with one slot makes sure only one job writes to the index at a time. The schema is managed with Alembic, which runs before the other services start and takes a Postgres advisory lock.

If search or the LLM is down, the API returns `503` instead of an empty answer. Redis has short timeouts and a circuit breaker, search falls back to BM25 when there is no Jina key, and a Langfuse failure doesn't affect requests. The answer cache is invalidated when the corpus changes, and sessions are kept in a separate Redis instance that doesn't evict.

## Tests

```bash
uv run pytest          # 222 tests, about 20 s, no running services needed
```

External systems are replaced with fakes: SQLite for Postgres, in-memory versions of OpenSearch's bulk and alias APIs, and `httpx.MockTransport` for arXiv and Ollama. The tests include fault injection (search or LLM down, Redis failing, a cut-off LLM stream, a hung dependency), data checks (repeat indexing, a paper edited during a rebuild, a timestamp collision, migrations on old schemas) and unit tests.

## Performance

| Metric | Value |
|---|---|
| Query embedding | ~370 ms (Jina API round trip) |
| Hybrid search | ~72 ms |
| Cached response | ~390 ms, 145× faster than a full LLM call |
| LLM generation (Llama 3.2 1B, Ollama on CPU) | ~51 s |
| PDF parsing (Docling on GPU) | 7–35 s per paper |

Retrieval and embedding take under 500 ms together. Generation is slow because Ollama runs on the CPU inside Docker, and GPU passthrough would help the most.

## Quick start

You need Docker and a free [Jina AI](https://jina.ai/) API key.

```bash
git clone https://github.com/aksh-ay06/RAG.git && cd RAG
cp .env.example .env              # set JINA_API_KEY and the two Langfuse secrets
docker compose up --build -d      # migrations run first, then 12 services start
docker exec rag-ollama ollama pull llama3.2:1b
uv run python gradio_launcher.py  # chat UI at http://localhost:7861
```

`make start`, `make migrate` and `make test` run the same commands on macOS and Linux.

| Service | URL |
|---|---|
| Chat UI | http://localhost:7861 |
| API docs | http://localhost:8000/docs |
| Health | http://localhost:8000/api/v1/health |
| Airflow | http://localhost:8080 |
| Langfuse | http://localhost:3000 |

To rebuild the index from Postgres, trigger `arxiv_reindex_all` in Airflow (add `recreate_index` if the mapping changed). The daily report shows ingestion and backlog sizes, and warns when the PDF backlog grows past `ARXIV__MAX_PDFS_PER_RUN`.

## Layout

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

## Next steps

- An evaluation set with RAGAS, so chunking, retrieval and prompt changes can be compared with numbers.
- A cross-encoder reranker over the top 20 results.
- HyDE query expansion for better recall on technical text.
- GPU inference for Ollama, which should bring generation from ~51 s to about 2 s.
- User accounts, so conversations persist across devices.
