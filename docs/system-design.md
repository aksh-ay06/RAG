# System design: arXiv RAG

This document describes how the system works today, why it is built this way, where it breaks, and what would have to change for it to grow. It matches the code as of commit `3dbed41` (December 2026). Anything not built yet is marked **Proposed**.

Setup and commands are in the [README](../README.md). The evaluation method is in [evals/README.md](../evals/README.md).

## 1. Summary

The system answers questions about arXiv cs.AI papers and cites the papers it used. A pipeline collects new papers every weekday, and an API searches them and writes answers with a language model that runs locally.

Four decisions shape everything else:

1. **PostgreSQL is the source of truth.** The search index is built from it and can be thrown away and rebuilt.
2. **Every write can be repeated safely.** A failed or repeated run never duplicates a paper or removes one from search.
3. **Access control is applied inside the search**, not to its results.
4. **Refusing is a normal outcome.** The system returns "no answer" with a reason instead of guessing.

The main limit today is the language model. It writes one answer at a time on a CPU, and it is the main source of wrong answers.

## 2. Requirements

### What it must do

| Need | How it is met |
|---|---|
| Keep up with new cs.AI papers and revisions of stored ones | Weekday pipeline with overlapping date windows |
| Search titles, abstracts and full text | Hybrid keyword and vector search over chunks |
| Answer questions with citations | Local LLM, limited to the retrieved excerpts |
| Support follow-up questions | Session history in Redis |
| Restrict papers to groups of users | Filter in both halves of the search |
| Say when the papers hold no answer | Relevance check, model refusal, citation check |

### Qualities it is designed for

| Quality | Target or rule |
|---|---|
| Correct after failure | A crash at any point loses no committed work, and the next run continues |
| Available while indexing | Search keeps serving during a full rebuild |
| Private | A caller cannot see, or infer the existence of, a paper outside their groups |
| Degrades in steps | Optional parts (Redis, embeddings, relevance model, Langfuse, PostgreSQL) can fail without stopping answers |
| Affordable | Runs on one 4-core machine without a GPU or a paid LLM |

### Out of scope

- High availability. Every service runs as a single copy on one machine.
- Papers submitted before ingestion began. They are not backfilled.
- Single sign-on, per-user rate limits and usage billing.
- Checking that a cited passage really supports the claim next to it.

## 3. Architecture

```mermaid
flowchart LR
    AX[arXiv] --> AF[Airflow<br/>weekday, hourly and<br/>rebuild jobs]
    AF <--> PG[(PostgreSQL<br/>source of truth)]
    AF -->|chunks and vectors| OS[(OpenSearch)]
    AF -->|new corpus generation| RS[(Redis state)]
    OS --> API[FastAPI<br/>with relevance model]
    RS <-->|sessions, generation| API
    RC[(Redis cache)] <-->|answers| API
    API <--> UI[Gradio chat<br/>and API clients]
    API <--> LLM[Ollama]
    API -.->|traces| LF[Langfuse]
```

Embeddings come from the Jina API or a local model. Airflow uses them for chunks, and the API uses them for questions.

Ingestion and serving share storage and code but never call each other. The API does not need PostgreSQL to answer; it reads it only for the health check.

| Component | Job | If it is down |
|---|---|---|
| PostgreSQL 16 | Papers, parsed text, processing state | Ingestion stops, answers continue |
| OpenSearch 2.19 | Keyword and vector search | API returns `503` |
| Ollama | Writes answers | API returns `503`, search still works |
| Redis cache | Stored answers, may be evicted | Every question is answered from scratch |
| Redis state | Sessions and the corpus generation, never evicted | No follow-up context, and the answer cache is skipped |
| Embeddings (Jina or local) | Vectors for chunks and questions | Search falls back to keywords, indexing waits |
| Relevance model | Rescores passages and detects missing answers | Answers continue without the check, health is `degraded` |
| Langfuse | Traces | No effect on requests |
| Airflow | Runs and retries the pipelines | The corpus stops updating |

Docker Compose runs 11 long-lived services and one migration job that must finish before Airflow starts.

## 4. Data model

### PostgreSQL: `papers`

One row per paper. `arxiv_id` is stored without its version suffix, so a revision updates the row instead of adding another.

| Columns | Purpose |
|---|---|
| `arxiv_id` (unique), `arxiv_version`, `arxiv_updated_at` | Identity and the newest revision seen |
| `title`, `authors`, `abstract`, `categories`, `published_date`, `pdf_url` | arXiv metadata |
| `allowed_groups` | Who may read it. `["public"]` by default, and an empty list means no one |
| `raw_text`, `sections`, `references`, `parser_used` | Parsed PDF |
| `pdf_processed`, `pdf_attempts`, `pdf_failed_permanently`, `pdf_last_error` | PDF progress |
| `version`, `indexed_version` | What changed, and what the search index holds |

**The version pair is the key idea.** SQLAlchemy raises `version` whenever a paper's row changes. After indexing, `indexed_version` is set to the version that was written. A paper needs indexing whenever the two differ.

This replaces a queue. There is nothing to lose or to keep in step, and the work left to do is always one query. Timestamps were rejected because two writes can share one and clocks can move backwards. The same counter gives optimistic locking: a write based on an outdated row fails instead of overwriting newer data.

Bookkeeping updates, such as counting a failed PDF download, deliberately leave `version` alone so they do not cause re-indexing.

### OpenSearch: chunks

The API searches an alias, `arxiv-papers-chunks`. The data sits in a physical index behind it, which can be replaced.

| Field | Notes |
|---|---|
| `_id` | `arxiv_id:chunk_index`, so writing twice overwrites |
| `chunk_text`, `title`, `abstract` | Lowercased, stemmed text. Keyword search weights them 3, 2 and 1 |
| `embedding` | HNSW (Lucene engine, cosine, `m` 16, `ef_construction` 128). 1,024 dimensions with Jina, 384 with the local model |
| `allowed_groups`, `categories` | Exact-match filters |
| `section_title`, `published_date`, `embedding_model` | Context for each chunk |

Paper details are copied onto every chunk, so a search needs no join. The cost is that changing a paper's title or groups means updating all of its chunks.

The mapping is strict, so an unexpected field fails loudly. There is one shard and no replica.

### Redis

| Key | Instance | Lifetime |
|---|---|---|
| `exact_cache:{hash}` | Cache (evicts freely) | 6 hours |
| `session:{owner}:{id}:history` | State (never evicts, persisted) | 24 hours after the last turn, newest 10 messages |
| `rag:corpus_generation` | State | No expiry |

The two instances exist because they need opposite memory rules. If the generation counter were evicted, outdated answers could be served again.

## 5. Ingestion

```mermaid
flowchart TD
    A[Weekdays 06:00 UTC] --> B[Fetch the date window<br/>and recent revisions]
    B --> C[Store new papers<br/>and revisions]
    C --> D[Parse up to 50 newest PDFs<br/>with Docling]
    H[Every hour] --> I[Read waiting PDFs<br/>with the quick parser]
    D --> P[(PostgreSQL)]
    I --> P
    P --> E{version differs from<br/>indexed_version?}
    E -->|yes| F[Chunk, embed, write]
    F --> G[Delete outdated chunks]
    G --> M[Mark as indexed<br/>if still the same version]
    M --> N[Raise the corpus generation]
```

### Finding papers

Each run scans from three days before the last successful run up to now. The overlap is needed because arXiv can announce a paper a day after it was submitted. If runs fail or are paused, the window grows to cover the gap. A second query finds revisions of papers submitted before the window.

Scanning the same dates again is cheap: papers already stored at that revision are skipped before any PDF work. A run reads metadata for at most 5,000 papers.

### Reading PDFs

| | Docling | Quick parser |
|---|---|---|
| Used for | 50 newest papers per weekday run | Everything else, and papers over Docling's limits |
| Method | Layout analysis with table structure | Text stored in the PDF, sections found by numbered headings |
| Speed | Minutes per paper on a CPU | 0.1 to 0.3 seconds per paper |
| Limits | 30 pages, 20 MB | 200 pages, 50 MB |
| Weakness | Slow | Rough tables and formulas |

arXiv allows one request every three seconds, so the hourly job handles about 1,000 papers per run. A one-slot Airflow pool keeps both jobs from calling arXiv at once.

Each result is saved as soon as it is ready. Failures are split in two: permanent ones (a broken file, or one over the limits) are never retried, and others get three attempts. If no download in a batch works, arXiv is probably down, so the hourly job stops and those failures are not counted.

Until its PDF is read, a paper is searchable by title and abstract.

### Chunking

Chunks follow the paper's own sections:

- **Under 100 words:** combined with neighbouring sections.
- **100 to 800 words:** one chunk.
- **Over 800 words:** split into 600-word pieces that overlap by 100 words.

Section chunks start with the paper's title and abstract, so a passage still makes sense alone. The relevance model skips that shared abstract. It reads only 512 tokens, and would otherwise score every chunk of a paper almost the same.

### Writing the index

Papers are handled 50 at a time, with one bulk write per batch:

1. Chunk and embed the papers.
2. Write the chunks under their fixed IDs.
3. Delete chunks left over from an earlier version.
4. Set `indexed_version`, but only if `version` has not changed since the papers were read.

Nothing is deleted until the new chunks are written, so a failure leaves the previous version searchable. If a batch fails, its papers are tried one by one, so one bad paper cannot block the rest.

| Failure | Result |
|---|---|
| Crash after writing, before marking | The paper is written again with the same IDs |
| Paper edited while being indexed | It stays pending and the next pass writes the new version |
| Embeddings unavailable | Papers stay pending and the old chunks keep serving |
| Every paper fails | The task fails visibly instead of reporting success |

### Rebuilding the index

A change to the mapping or the embedding size needs a new index. The rebuild fills one beside the live index, then switches the alias in a single step. If more than 1% of papers fail, the new index is deleted and the old one stays. A second one-slot pool allows one index writer at a time.

The API must embed questions with the same model that built the live index. A model change therefore needs the API setting and the alias switched together. Nothing checks this today, and two models with the same vector size would mix without an error.

## 6. Answering a question

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant R as Redis
    participant S as OpenSearch
    participant X as Relevance model
    participant L as Ollama

    C->>A: POST /ask with question, optional session
    A->>A: Identify the caller and their groups
    alt No session
        A->>R: Look for a cached answer
    else Session given
        A->>R: Load recent messages
    end
    opt Cached answer found
        A-->>C: Cached answer
    end
    A->>A: Embed the question
    A->>S: Hybrid search, filtered by groups
    S-->>A: Best passages
    A->>X: Rescore them
    alt Best score is too low
        A-->>C: No answer, low_relevance
    else Relevant enough
        A->>L: Prompt with passages and history
        L-->>A: Answer or NO_ANSWER
        A->>A: Check the cited papers
        A->>R: Save the turn, cache if no session
        A-->>C: Answer with sources, or a reason
    end
```

**Search.** Keyword (BM25) and vector search each find up to 100 candidates. Reciprocal rank fusion combines them by position, `1 / (60 + rank)`, which avoids tuning weights between two unrelated scores.

**Relevance check.** A small cross-encoder rescores the top 5 passages, or more if the caller asks for more. Fused scores only express order, so the best result looks equally good for any question. The cross-encoder's score does not have that problem. Below -1.67, the system refuses without calling the LLM.

**Follow-ups.** "What are its limits?" means nothing alone. The previous question is added to the search, and passages are scored against both forms.

**Prompt.** It is built to fit 7,680 tokens, which leaves 512 of the 8,192 for the answer. History may use a quarter of the space. The lowest-ranked passages are dropped first, and only papers the model actually saw are listed as sources. This matters because Ollama cuts an oversized prompt from the start, where the rules are, without reporting an error.

**Refusals.** Every refusal uses the same sentence, whether the paper is missing or restricted.

| Reason | Meaning | LLM used |
|---|---|---|
| `no_match` | Search found nothing | No |
| `low_relevance` | The best passage does not address the question | No |
| `model_declined` | The model found no answer in the passages | Yes |
| `unsupported_citation` | It cited a paper it was not shown | Yes |

The citation check only proves the paper was in the prompt. It does not prove the paper supports the claim.

**Streaming.** `/stream` sends the same answer as server-sent events. Search finishes before the response starts, so an outage there is still a proper `503`. The opening characters are held back until they cannot be the start of a refusal. If the model declines later, the final event replaces the text already shown.

**Caching.** Only questions without a session are cached. The key covers the question, model, search options, caller's groups and corpus generation. Raising the generation makes all earlier answers unreachable, with nothing to delete.

### API

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/ask` | One JSON answer |
| `POST /api/v1/stream` | The same answer as a stream |
| `POST /api/v1/hybrid-search/` | Search results without an LLM |
| `GET /api/v1/health` | Status of each dependency |

| Status | Meaning |
|---|---|
| `200` with `answered: false` | A valid "no answer" |
| `400` | Model not on the allowed list |
| `401` | A key was sent but is wrong |
| `422` | Invalid request, such as a question over 1,000 characters |
| `503` | Search or the LLM is unavailable, or the queue is full (with `Retry-After`) |

## 7. Access control and privacy

Callers send an API key, and only its SHA-256 hash is stored in the configuration. A key maps to a user and groups. No key means public papers only. A wrong key is rejected, so a typo cannot look like "nothing found".

The group filter runs inside both halves of the search. Filtering only the keyword half leaked 33 of 4,000 results in testing. Lucene applies the filter while it searches the vectors, so restricted users still get full result lists.

Defaults fail closed: code that forgets to pass groups searches public papers, and a chunk without groups is readable by no one.

| Data | Protection |
|---|---|
| Cached answers | Separated by the caller's groups |
| Sessions | Separated by user and groups, so losing a group ends the conversation |
| Traces | Callers with groups are traced as timings and sizes only |
| OpenSearch and the other data stores | Published on localhost only, or not at all |

**What this does not cover:**

- OpenSearch has its security plugin off. Anyone who can reach the port can read everything.
- With Jina, questions and paper text, including restricted ones, are sent to an outside service. Use local embeddings if that is not acceptable.
- The API logs the first 50 characters of each search, even for callers whose text is kept out of traces.
- Compose serves plain HTTP, and publishes the API, Airflow and Langfuse on every network interface.

## 8. Handling failure and load

**Redis** calls time out within about a second and then pause for 30 seconds, so an outage costs one short delay instead of one per request.

**The LLM queue** allows one answer at a time and four waiting, for up to two minutes. Further requests get a `503` at once. Clients that disconnect while streaming free their place.

**Slow libraries** (OpenSearch, the relevance model, local embeddings) run in threads, so one slow call does not stall other requests.

### Capacity

These are estimates from the measured times in the README, on a 4-core laptop CPU:

| | From abstracts | From full papers |
|---|---|---|
| Time to write an answer | About 25 s | 74 to 116 s |
| Answers per hour | About 140 | About 30 to 50 |

The queue settings suit abstracts but not full papers. At about 90 seconds an answer, the second person in line would wait about three minutes and be turned away at two. For full papers on a CPU, `OLLAMA_MAX_WAITING=1` is more honest.

| Resource | At 10,000 full papers | Basis |
|---|---|---|
| Chunks | About 230,000 | 23 per paper, measured on 1,000 papers |
| Vector memory at 1,024 dimensions | About 1.1 GB | `1.1 × (4 × dimensions + 8 × m)` bytes per vector |
| Vector memory at 384 dimensions | About 0.4 GB | Same formula |
| Download time | About 8 hours | One request every 3 seconds |
| Embedding time on a CPU | 14 to 28 hours | README estimate |

OpenSearch has a 512 MB heap in Compose. Vectors are read through the operating system's file cache, so the machine needs free memory beyond the heap.

## 9. Quality

Measured on 10,000 papers (titles and abstracts) and 402 labelled questions:

| Search | Right papers in the top 3 | Top 10 |
|---|---|---|
| Keyword only | 62.4% | 71.8% |
| Vector only | 63.3% | 73.6% |
| Hybrid | 67.0% | 79.6% |
| Hybrid, then rescored | 69.7% | 79.6% |

- **Hybrid beats keyword search** (95% interval: +1.1 to +8.0 points). Its lead over vector search, and the gain from rescoring, are not conclusive.
- **Access control:** 0 of 12,000 results went to the wrong user.
- **Off-topic questions:** 10 of 10 refused, and 9 of 201 answerable ones wrongly refused.
- **Near misses are the weak spot.** When the right paper was missing but similar ones remained, the relevance check refused only 12 of 75. In a sample of 10, the full system gave a wrong answer to 5.

The 329 automated tests use in-memory stand-ins, so they check logic and failure handling without real services. They do not prove that OpenSearch, Redis or Ollama behave the same way.

## 10. Operations

- **Schema changes** run through Alembic in a separate job. Airflow waits for it, and a PostgreSQL lock stops two migrations from overlapping.
- **Health** checks run at the same time with a five-second limit each. Redis is reported but does not affect the overall status.
- **The daily report** logs new papers, chunks and backlog sizes. It warns when the PDF backlog needs more than two days.
- **Traces** in Langfuse show the time spent embedding, searching and generating.
- **Production mode** refuses to start with debug on or the development database password.

**Missing today:** metrics and alerts, database backups, and any notice when a pipeline fails. PostgreSQL is the only store that must be backed up. Parsed text and access rules live there, and the search index can be rebuilt from it.

## 11. Decisions and trade-offs

| Decision | Alternative | Why | Cost |
|---|---|---|---|
| Version counter on each row | Message queue | No second system to keep in step | Finds work by polling, not instantly |
| OpenSearch for both searches | A separate vector database | One filter, one index, built-in fusion | Heavier than a small vector library |
| Rank fusion | Weighted scores | Nothing to tune | Scores say nothing about relevance |
| Cross-encoder on 5 passages | 20 passages | Five times faster, no less accurate in testing | Cannot rescue a paper ranked below 5 |
| Local LLM | Hosted API | No key, no cost per question, text stays local | Slow, and weaker answers |
| Exact-match cache | Matching similar questions | Never returns the answer to a different question | Fewer hits |
| Two PDF parsers | Docling only | Full text within hours, not weeks | Rough tables in most papers |
| Groups copied onto chunks | Look up access per search | Filter runs inside the search | A change must update every chunk |

## 12. Known problems

These were found while writing this document. None has been fixed. Problems 1, 2 and 4 were reproduced by running the project's own classes with in-memory stand-ins, and the rest come from reading the code.

### 1. A restricted paper can come back through the cache

`store_response` reads the corpus generation when it saves the answer, not when the search ran. If a paper is restricted while an answer from it is being written (25 seconds or more), that answer is saved under the new generation. Anyone with the same groups as the original caller who asks the same question can then get it for up to 6 hours.

**Fix (Proposed):** read the generation before searching, pass it through, and save under that value. The answer then becomes unreachable, as intended. The same fix stops outdated answers after normal indexing.

### 2. A full rebuild can undo a restriction

If a paper is restricted after a `recreate_index` rebuild has copied it, the live index is updated but the new one still holds the old groups. After the switch, the paper is readable again until the next indexing run. That is up to an hour with the backlog job on, and possibly until the next weekday run without it.

**Fix (Proposed):** before switching the alias, copy the current groups from PostgreSQL to every paper whose version changed during the rebuild. Block access changes for the moment of the switch, and index the remaining pending papers straight afterwards.

### 3. Old conversations keep restricted text

Losing a group ends a user's conversations, but restricting a paper does not. Earlier answers that quote it stay in the session, and in later prompts, for up to 24 hours after the last turn.

**Fix (Proposed):** store the paper IDs behind each turn, and drop turns whose papers the caller can no longer read.

### 4. Repeated section titles lose text

The chunker keys sections by title. If a paper has two sections with the same title, only the last one is indexed, and nothing reports the loss.

**Fix (Proposed):** keep sections as a list instead of a dictionary, then re-index.

### 5. Smaller gaps

- **Unrecorded refusals:** when search finds nothing relevant, the turn is not added to the session, so the next question loses that context.
- **Unused service:** Compose runs ClickHouse, which Langfuse 2 does not use. Removing it frees memory.

## 13. Growing the system

Each step solves the limit that appears next, so the order matters.

| Stage | Limit reached | Change (all Proposed) |
|---|---|---|
| Now: one user, one machine | Wrong answers | Fix section 12, then use a larger model and check that passages support each claim |
| A small team | One answer at a time | Run the model on a GPU server that batches requests, add rate limits per user, HTTPS and single sign-on |
| Several API copies | The LLM queue is counted per process | Move the limit to the model server or Redis, and put a load balancer in front |
| 100,000 papers | Vector memory of about 11 GB, and embedding time | Compress vectors or use 384 dimensions, embed on a GPU, add shards |
| Must not go down | Every store is a single copy | Managed PostgreSQL with backups, three OpenSearch nodes with replicas, replicated Redis state |

The API keeps no user data in memory between requests, so adding copies is simple once the LLM limit is shared. The pipeline does not need to scale out: arXiv's request limit is reached first.

### Suggested order of work

1. Fix the cache race (section 12.1). It is small, and it is a privacy fault.
2. Fix the rebuild race (section 12.2).
3. Keep sections with repeated titles (section 12.4), then re-index.
4. Add PostgreSQL backups and an alert when a pipeline fails.
5. Use a larger model, then repeat the refusal and wrong-answer tests.
6. Run the full evaluation on 10,000 full papers.

## 14. Open questions

- Is sending text to Jina acceptable once restricted papers are real? If not, local embeddings should be the default.
- How quickly must a restriction take effect? "At once" means the first three problems in section 12 block a release.
- How long may an answer take? This decides whether a GPU is required.
- Is a wrong answer worse than a refusal? A stricter threshold (-0.81) refused 24% of near misses instead of 16%, but wrongly refused 7% of answerable questions instead of 4.5%.
