# Evaluation

Runs the project's own pipeline (PostgreSQL, chunking, embeddings, OpenSearch, reranker, Ollama) on 10,000 papers from [LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch). Results are in `results/`.

## Run it

These containers use their own names and ports, so the evaluation cannot touch the data in `compose.yml`.

```bash
docker run -d --name rageval-opensearch -p 127.0.0.1:19200:9200 -e discovery.type=single-node \
  -e DISABLE_SECURITY_PLUGIN=true -e "OPENSEARCH_JAVA_OPTS=-Xms1g -Xmx1g" opensearchproject/opensearch:2.19.0
docker run -d --name rageval-postgres -p 127.0.0.1:15432:5432 -e POSTGRES_DB=rag_db \
  -e POSTGRES_USER=rag_user -e POSTGRES_PASSWORD=eval_only postgres:16-alpine
docker run -d --name rageval-ollama -p 127.0.0.1:21434:11434 ollama/ollama:0.11.2
docker exec rageval-ollama ollama pull llama3.2:1b

export POSTGRES_DATABASE_URL=postgresql+psycopg2://rag_user:eval_only@localhost:15432/rag_db
uv run alembic upgrade head
uv run --with pyarrow python -m evals.prepare        # choose papers and questions (33 MB download)
uv run python -m evals.build_index                   # about 25 minutes on a 4-core CPU
uv run python -m evals.run_retrieval collect         # about 10 minutes, resumable
uv run python -m evals.run_retrieval report
uv run python -m evals.run_retrieval access
uv run python -m evals.run_answers                   # about 25 minutes, resumable
```

## Questions

- **Answerable (402):** the labelled papers are in the index.
- **Removed (150):** the labelled papers were left out, so close matches exist but not the answer.
- **Off-topic (20):** everyday questions, written for this evaluation.

## What to keep in mind

- LitSearch labels one or two papers per question. Another paper may also answer it, so recall is understated, and some "removed" questions may have a fair answer left in the index.
- Every labelled paper of an answerable question is in the index, and the other papers are a random sample.
- Papers are title and abstract only, one chunk each. Full texts would give several times more chunks.
- Access lists are assigned by a hash of the paper ID. Leaks are judged by that rule, not by what the index stores.
- Settings were chosen here too: no fuzzy matching, and 5 rescored passages instead of 20, were picked on these same questions. Only the refusal threshold was tuned on a separate half.
- `answers.json` holds every sampled LLM answer. 25 questions show the behaviour; they are too few for a rate.
