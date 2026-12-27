"""Shared setup for the evaluation: data, users, and connections.

The data is LitSearch (princeton-nlp/LitSearch on Hugging Face): computer-science papers
and literature-search questions labelled with the papers that answer them.
"""

import hashlib
import json
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("RAG_EVAL_DATA", Path.home() / ".cache" / "rag-eval"))
RESULTS_DIR = Path(__file__).parent / "results"

# Separate ports from compose.yml, so an evaluation can never write to the real services.
os.environ.setdefault("POSTGRES_DATABASE_URL", "postgresql+psycopg2://rag_user:eval_only@localhost:15432/rag_db")
os.environ.setdefault("OPENSEARCH__HOST", "http://localhost:19200")
os.environ.setdefault("OPENSEARCH__VECTOR_DIMENSION", "384")
os.environ.setdefault("OPENSEARCH__TIMEOUT_SECONDS", "60")
os.environ.setdefault("EMBEDDING__PROVIDER", "local")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:21434")
os.environ.setdefault("LANGFUSE__ENABLED", "false")

CORPUS_SIZE = 10_000
HELD_OUT_QUESTIONS = 150  # their labelled papers are left out of the corpus
SEED = 7

# Share of documents per access list, assigned by a hash of the paper ID.
ACCESS_LISTS = [(0.60, ["public"]), (0.80, ["research"]), (0.90, ["legal"]), (0.98, ["research", "legal"]), (1.0, ["board"])]
ALL_GROUPS = ["board", "legal", "public", "research"]
USERS = {"anonymous": [], "researcher": ["research"], "lawyer": ["legal"], "board member": ["board"]}


def groups_for(paper_id: str) -> list[str]:
    position = int(hashlib.sha256(paper_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return next(groups for limit, groups in ACCESS_LISTS if position <= limit)


def load(name: str):
    return json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


def save_result(name: str, result: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
