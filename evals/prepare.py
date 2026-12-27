"""Choose the 10,000 papers and split the questions. Needs pyarrow and huggingface_hub:

    uv run --with pyarrow python -m evals.prepare

Held-out questions have their labelled papers removed from the corpus. They are the hard
kind of unanswerable: real questions in the same field, with thousands of near misses.
"""

import json
import random
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from evals.common import CORPUS_SIZE, DATA_DIR, HELD_OUT_QUESTIONS, SEED

BASE = "datasets/princeton-nlp/LitSearch/"


def download() -> None:
    """Fetch only the columns used here (about 33 MB of the 1.3 GB)."""
    if (DATA_DIR / "corpus.parquet").exists():
        return
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    def part(i: int) -> pa.Table:
        with fs.open(f"{BASE}corpus_clean/full-0000{i}-of-00006.parquet") as f:
            return pq.ParquetFile(f, pre_buffer=True).read(columns=["corpusid", "title", "abstract"])

    with ThreadPoolExecutor(6) as pool:
        corpus = pa.concat_tables(pool.map(part, range(6)))
    with fs.open(f"{BASE}query/full-00000-of-00001.parquet") as f:
        pq.write_table(pq.read_table(f), DATA_DIR / "queries.parquet")
    pq.write_table(corpus, DATA_DIR / "corpus.parquet")


def main() -> None:
    download()
    rng = random.Random(SEED)
    papers = {
        str(row["corpusid"]): row
        for row in pq.read_table(DATA_DIR / "corpus.parquet").to_pylist()
        if (row["title"] or "").strip() and len((row["abstract"] or "").split()) >= 20
    }
    questions = [
        {"question": row["query"], "gold": [str(i) for i in row["corpusids"]]}
        for row in pq.read_table(DATA_DIR / "queries.parquet").to_pylist()
    ]
    # A labelled paper without an abstract cannot be found by its content.
    questions = [q for q in questions if all(gold in papers for gold in q["gold"])]
    rng.shuffle(questions)

    held_out, removed = questions[:HELD_OUT_QUESTIONS], set()
    for question in held_out:
        removed.update(question["gold"])
    # Drop questions that share a paper with a held-out one: they are neither kind.
    answerable = [q for q in questions[HELD_OUT_QUESTIONS:] if not removed & set(q["gold"])]

    chosen = {gold for q in answerable for gold in q["gold"]}
    others = sorted(set(papers) - chosen - removed)
    chosen.update(rng.sample(others, CORPUS_SIZE - len(chosen)))
    assert len(chosen) == CORPUS_SIZE and not chosen & removed

    corpus = [{"id": i, "title": papers[i]["title"], "abstract": papers[i]["abstract"]} for i in sorted(chosen)]
    for name, data in (("corpus", corpus), ("answerable", answerable), ("held_out", held_out)):
        (DATA_DIR / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(corpus)} papers, {len(answerable)} answerable and {len(held_out)} held-out questions")


if __name__ == "__main__":
    main()
