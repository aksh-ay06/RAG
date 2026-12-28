# arXiv RAG

Question answering over arXiv cs.AI papers. A daily pipeline ingests new papers and their PDFs, and a FastAPI service answers questions about them using hybrid search and a local LLM, including follow-up questions. It doesn't need an OpenAI key.

Python 3.12, FastAPI, OpenSearch, PostgreSQL, Airflow, Ollama, Redis, Docling, Langfuse and Docker Compose. 334 tests.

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

Search combines BM25 and k-NN with reciprocal rank fusion, so it finds both exact terms and paraphrases without weights to tune. A small cross-encoder then rescores the top 5 and decides whether they are relevant enough to answer from. Docling extracts each paper's sections, and chunks follow section boundaries (600 words with a 100-word overlap).

Papers are indexed in batches of 50, with one embedding call and one bulk write per batch. A paper whose PDF is not parsed yet is searchable by title and abstract, and its full text replaces that later.

Each weekday run parses the 50 newest papers with Docling. Everything else goes to the hourly `arxiv_pdf_backlog` DAG, which reads the text stored in the PDF (0.1 to 0.3 seconds per paper) and finds sections by their numbered headings. Tables and formulas come out rougher than with Docling. arXiv's limit of one request every 3 seconds makes that about 1,000 papers an hour. Papers over Docling's 30-page limit are read the same way.

Indexing can be rerun safely. Chunks have deterministic IDs (`arxiv_id:chunk_index`), and old chunks are deleted only after the new ones are written, so a retry never duplicates a paper and a failure never removes one from search. Changes are tracked with a row version counter instead of timestamps, since two writes in the same clock tick, or a clock going backwards, could hide an update.

Each run re-scans the last few days, because arXiv sometimes publishes late submissions a day later, and a second query picks up revisions of older papers. Each paper is written in its own transaction, and PDF failures are split into permanent ones (such as going over the page limit) and ones worth retrying.

A full rebuild creates a new index next to the live one and then swaps an alias, and papers that change during the rebuild are queued again. An Airflow pool with one slot makes sure only one job writes to the index at a time. The schema is managed with Alembic, which runs before the other services start and takes a Postgres advisory lock.

If search or the LLM is down, the API returns `503` instead of an empty answer. It starts and answers without PostgreSQL, which only ingestion needs. Redis has short timeouts and a circuit breaker, search falls back to BM25 when there is no Jina key, and a Langfuse failure doesn't affect requests. The answer cache is invalidated when the corpus changes, and sessions are kept in a separate Redis instance that doesn't evict.

## Access control

Each paper has a list of groups that may read it (`papers.allowed_groups`, `public` by default). Callers send `Authorization: Bearer <key>`, and keys map to a user and groups in `AUTH__API_KEYS`, stored as SHA-256 hashes. Without a key you see public papers only, and a wrong key gets a `401`.

```bash
python -m src.services.access 2401.00001 research legal   # only these groups
python -m src.services.access 2401.00001 --nobody
```

- OpenSearch applies the filter inside both the BM25 and the vector search. Filtering BM25 alone is not enough: the vector half still returned restricted papers.
- Cached answers are kept per set of groups, and conversations per user.
- Forgetting to pass groups in code searches public papers only, and a chunk without groups is readable by no one.
- A refusal reads the same whether the paper is missing or restricted.
- A change applies to search as soon as the command returns.

The chat UI sends no key, so it shows public papers only. The filter protects the API, not OpenSearch itself, so Compose publishes OpenSearch and the other internal services on localhost only.

Langfuse shows every trace to everyone who can log in. For callers with groups, traces therefore hold only timings and sizes: no question, prompt, answer or paper IDs. Requests that can only reach public papers are traced in full.

## When there is no answer

The response has `"answered": false`, no sources, and a reason:

| `no_answer_reason` | Meaning | LLM called |
|---|---|---|
| `no_match` | Search found nothing | no |
| `low_relevance` | The best passage does not address the question | no |
| `model_declined` | The model found no answer in the excerpts | yes |
| `unsupported_citation` | The model cited a paper it was not shown | yes |

`/health` lists the relevance check. If its model fails to load, answers continue without it and the overall status is `degraded`.

## Load limits

- **Context:** prompts are built to fit `OLLAMA_NUM_CTX` (8,192 tokens, prompt and answer together). Lower-ranked passages and older messages are left out first, and only papers the model was shown are listed as sources. Ollama would otherwise cut the start of the prompt, where the rules are, without an error.
- **Queue:** one answer is generated at a time (`OLLAMA_MAX_CONCURRENT`) and four requests can wait (`OLLAMA_MAX_WAITING`), for up to two minutes. Any more get a `503` with `Retry-After`.
- **Models:** callers can only choose from `OLLAMA_ALLOWED_MODELS`.

The queue is per API worker. The image runs one worker; set `WEB_CONCURRENCY` for more.

## Tests

GitHub runs the tests on every pull request and on every push to `main`.

```bash
uv run pytest          # 334 tests, no running services needed
```

External systems are replaced with fakes: SQLite for Postgres, in-memory versions of OpenSearch's bulk and alias APIs, and `httpx.MockTransport` for arXiv and Ollama. The tests include fault injection (search or LLM down, Redis failing, a cut-off LLM stream, a hung dependency), data checks (repeat indexing, a paper edited during a rebuild, a timestamp collision, migrations on old schemas) and unit tests.

## Performance

Median times on a 4-core laptop CPU (i7-8565U) without a GPU, with local embeddings and the 10,000-paper index from the evaluation below:

| Step | Time |
|---|---|
| Embedding the question | 30 ms |
| Hybrid search | 192 ms |
| Rescoring the top 5 | 378 ms |
| Writing the answer, from abstracts (Llama 3.2 1B) | 25 s, range 16 to 66 s (16 answers) |

With passages from full papers, three first-time answers in the [notebooks](notebooks/README.md) took 74, 89 and 116 seconds. A repeated question came back from the cache in 43 ms, measured with an in-memory stand-in for Redis.

Nearly all the time goes to the LLM, so a GPU for Ollama would help the most.

## Evaluation

Measured on 10,000 computer-science papers (title and abstract) from [LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch), with bge-small embeddings, on the same laptop. Steps to reproduce are in [`evals/`](evals/README.md).

**Retrieval**, 402 questions labelled with the papers that answer them:

| | Recall@1 | Recall@3 | Recall@10 | MRR@10 | Median time |
|---|---|---|---|---|---|
| BM25 | 47.5% | 62.4% | 71.8% | 0.565 | 39 ms |
| Vector | 47.4% | 63.3% | 73.6% | 0.570 | 43 ms |
| Hybrid (RRF) | 51.4% | 67.0% | 79.6% | 0.618 | 222 ms |
| Hybrid + rescoring the top 5 | 53.9% | 69.7% | 79.6% | 0.638 | 600 ms |

In the top 3, hybrid search finds more than BM25 (95% interval +1.1 to +8.0 points). Its lead over vector search (-0.1 to +7.5) and the gain from rescoring (+0.0 to +5.3) are not conclusive; rescoring is there mainly to detect missing answers.

**Access control**, 100 questions as 4 users in 3 search modes: 12,000 results checked, 0 outside the user's groups. Filtering only the BM25 half leaked 33 of 4,000 hybrid results.

**Refusals**, with the threshold chosen on one half of the questions and measured on the other:

| Question | Refused by the relevance check |
|---|---|
| Off-topic (should refuse) | 10 of 10 |
| Answerable (should not refuse) | 9 of 201 (4.5%) |
| Same field, but the right paper was removed (should refuse) | 12 of 75 (16.0%) |

The last row is the weak spot. Those are real questions whose papers were removed from the index, so close matches remain, and neither this check nor a 1B model separates "close" from "answers it". In a sample of 10 of them, the full pipeline refused 3, the model said in its own words that it found nothing in 2, and it gave a wrong answer in 5. The 1B model also errs the other way: shown the right paper for 7 answerable questions, it declined 4.

**Indexing**: 10,000 papers in 24 minutes (6.9 per second), nearly all of it computing embeddings on the CPU. That was titles and abstracts. For full papers, at about 23 chunks each: about 8 hours to download 10,000 at arXiv's rate limit, and 14 to 28 hours to embed them on the CPU.

**Full papers**, a smaller check on 1,000 papers (23,056 chunks) with the same 402 questions: hybrid search with rescoring found 73.6% of the labelled papers in the top 1, 85.2% in the top 3 and 91.4% in the top 10. Do not compare these with the figures above: the index was ten times smaller, which makes the right paper easier to find. Leaving reference lists out of the index made no measurable difference (85.0% in the top 3), so they stay in. The script for this check is not in the repository.

## Quick start

You need Docker and a free [Jina AI](https://jina.ai/) API key, or set `EMBEDDING__PROVIDER=local` and `OPENSEARCH__VECTOR_DIMENSION=384` to compute embeddings on your own CPU.

```bash
git clone https://github.com/aksh-ay06/RAG.git && cd RAG
cp .env.example .env              # set JINA_API_KEY and the two Langfuse secrets
docker compose up --build -d      # runs the migrations and starts 11 services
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

Upgrading from a version without access control: after migrating, trigger `arxiv_reindex_all` with `recreate_index`. The old index cannot be filtered, so searches fail until then.

To rebuild the index from Postgres, trigger `arxiv_reindex_all` in Airflow (add `recreate_index` if the mapping changed). Turn on `arxiv_pdf_backlog` as well as the daily DAG. The daily report shows backlog sizes, and warns when the PDF backlog needs more than two days to clear.

## Layout

```
src/
  routers/        /ask, /stream, /hybrid-search, /health
  services/       rag (pipeline), opensearch, cache, arxiv, pdf_parser,
                  indexing, embeddings, reranker, ollama, langfuse
  repositories/   paper persistence (caller owns transactions)
  models/, schemas/, config.py
airflow/dags/     daily ingestion, hourly PDF backlog, manual index rebuild
migrations/       Alembic schema and data migrations
tests/            unit, integration and fault-injection tests
evals/            10,000-paper evaluation: accuracy, access control, refusals
notebooks/        seven walkthroughs, from checking the setup to follow-up questions
```

## Next steps

- A larger LLM, and a check that the cited passage supports each claim. The 1B model is the main source of wrong answers.
- The full evaluation on 10,000 full papers; so far only 1,000 have been tested.
- HyDE query expansion for better recall on technical text.
- GPU inference for Ollama, since generation takes most of the response time.
- Single sign-on instead of API keys.
