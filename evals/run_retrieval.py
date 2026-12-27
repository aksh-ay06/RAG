"""Retrieval accuracy, access control and refusals on the 10,000-paper index.

    uv run python -m evals.run_retrieval collect    # run every question once (slow part, resumable)
    uv run python -m evals.run_retrieval report     # compute the numbers from the saved runs

Uses the application's own client, embedder and reranker, not a reimplementation.
"""

import argparse
import asyncio
import json
import logging
import math
import random
import statistics
import time

from evals.common import ALL_GROUPS, DATA_DIR, SEED, USERS, groups_for, load, save_result

DEPTH = 20
RUNS_FILE = DATA_DIR / "runs.jsonl"
MODES = ("bm25", "vector", "hybrid", "hybrid+rerank")

# Everyday questions no computer-science corpus answers: the easy kind of unanswerable.
OFF_TOPIC = [
    "What is the best temperature for roasting a chicken?",
    "Who won the 1998 FIFA World Cup?",
    "How do I change the oil in a Honda Civic?",
    "What are the visa requirements for visiting Japan?",
    "How often should I water a cactus?",
    "What is the capital of Mongolia?",
    "How do I remove a red wine stain from a carpet?",
    "What time do banks open on Saturdays?",
    "Which vitamins are found in oranges?",
    "How do I file a home insurance claim after a flood?",
    "What is our company's parental leave policy?",
    "How many players are on a rugby team?",
    "What is the current price of gold?",
    "How do I train a puppy to sit?",
    "Who painted the Sistine Chapel ceiling?",
    "What is the tax deadline for small businesses?",
    "How long does it take to boil an egg?",
    "What are the symptoms of a sprained ankle?",
    "How do I tie a bow tie?",
    "Which airline flies direct from Pittsburgh to London?",
]


def questions() -> list[dict]:
    rows = [{"kind": "answerable", **q} for q in load("answerable")]
    rows += [{"kind": "held_out", **q} for q in load("held_out")]
    rows += [{"kind": "off_topic", "question": q, "gold": []} for q in OFF_TOPIC]
    return rows


async def collect() -> None:
    from src.config import get_settings
    from src.services.embeddings.factory import make_embeddings_client
    from src.services.opensearch.factory import make_opensearch_client
    from src.services.reranker.client import make_reranker

    settings = get_settings()
    search, embedder, reranker = make_opensearch_client(), make_embeddings_client(settings), make_reranker(settings)
    done = set()
    if RUNS_FILE.exists():
        done = {json.loads(line)["question"] for line in RUNS_FILE.read_text(encoding="utf-8").splitlines()}

    def timed(call):
        started = time.perf_counter()
        return call(), (time.perf_counter() - started) * 1000

    todo = [q for q in questions() if q["question"] not in done]
    random.Random(SEED).shuffle(todo)  # so timings of every kind come from the same conditions
    with RUNS_FILE.open("a", encoding="utf-8") as out:
        for row in todo:
            query, ms, ranked = row["question"], {}, {}
            started = time.perf_counter()
            vector = await embedder.embed_query(query)
            ms["embed"] = (time.perf_counter() - started) * 1000
            bm25, ms["bm25"] = timed(lambda: search.search_unified(query, size=DEPTH, use_hybrid=False, groups=ALL_GROUPS)["hits"])
            knn, ms["vector"] = timed(lambda: search.search_chunks_vector(vector, size=DEPTH, groups=ALL_GROUPS)["hits"])
            hybrid, ms["hybrid"] = timed(lambda: search.search_unified(query, vector, size=DEPTH, groups=ALL_GROUPS)["hits"])
            started = time.perf_counter()
            top_k = reranker.candidates  # as the application does; the rest keep their search order
            reranked = await reranker.rerank([query], hybrid[:top_k]) + hybrid[top_k:]
            ms["rerank"] = (time.perf_counter() - started) * 1000
            for mode, hits in zip(MODES, (bm25, knn, hybrid, reranked)):
                ranked[mode] = [hit["arxiv_id"] for hit in hits]
            top = {"bm25": bm25[0]["score"] if bm25 else 0.0, "vector": knn[0]["score"], "rerank": reranked[0]["relevance"]}
            top["hybrid"] = hybrid[0]["score"]
            out.write(json.dumps({**row, "ranked": ranked, "top_score": top, "ms": ms}) + "\n")
            out.flush()


def ranking_metrics(rows: list[dict], mode: str) -> dict:
    """Recall@k is the share of labelled papers found in the top k, averaged over questions."""
    recalls, reciprocal, ndcg = {1: [], 3: [], 5: [], 10: [], 20: []}, [], []
    for row in rows:
        gold, ranked = set(row["gold"]), row["ranked"][mode]
        for k in recalls:
            recalls[k].append(len(gold & set(ranked[:k])) / len(gold))
        ranks = [i for i, paper in enumerate(ranked[:10], 1) if paper in gold]
        reciprocal.append(1 / ranks[0] if ranks else 0.0)
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), 10) + 1))
        ndcg.append(sum(1 / math.log2(i + 1) for i in ranks) / ideal)
    result = {f"recall@{k}": statistics.mean(v) for k, v in recalls.items()}
    return {key: round(value, 3) for key, value in {**result, "mrr@10": statistics.mean(reciprocal), "ndcg@10": statistics.mean(ndcg)}.items()}


def bootstrap_difference(rows: list[dict], a: str, b: str) -> list[float]:
    """95% interval for recall@3 of ``b`` minus ``a``, resampling questions."""
    diffs = [
        len(set(r["gold"]) & set(r["ranked"][b][:3])) / len(r["gold"]) - len(set(r["gold"]) & set(r["ranked"][a][:3])) / len(r["gold"])
        for r in rows
    ]
    rng = random.Random(SEED)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return [round(means[50], 3), round(means[1949], 3)]


def auroc(positive: list[float], negative: list[float]) -> float:
    """Chance that an answerable question scores above an unanswerable one (0.5 is guessing)."""
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return round(wins / (len(positive) * len(negative)), 3)


def percentile(values: list[float], q: float) -> float:
    return round(sorted(values)[min(int(len(values) * q), len(values) - 1)], 1)


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Halve each kind of question: the threshold is chosen on one half, reported on the other."""
    tune, test = [], []
    for kind in ("answerable", "held_out", "off_topic"):
        group = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["question"])
        random.Random(SEED).shuffle(group)
        tune += group[: len(group) // 2]
        test += group[len(group) // 2 :]
    return tune, test


def refusal_rates(rows: list[dict], threshold: float) -> dict:
    return {
        kind: round(statistics.mean(r["top_score"]["rerank"] < threshold for r in rows if r["kind"] == kind), 3)
        for kind in ("answerable", "held_out", "off_topic")
    }


def report() -> None:
    from src.config import get_settings

    rows = [json.loads(line) for line in RUNS_FILE.read_text(encoding="utf-8").splitlines()]
    answerable = [r for r in rows if r["kind"] == "answerable"]
    save_result(
        "retrieval",
        {
            "papers": len(load("corpus")),
            "questions": len(answerable),
            "accuracy": {mode: ranking_metrics(answerable, mode) for mode in MODES},
            "recall@3_gain_95ci": {
                "hybrid over bm25": bootstrap_difference(answerable, "bm25", "hybrid"),
                "hybrid over vector": bootstrap_difference(answerable, "vector", "hybrid"),
                "reranking over hybrid": bootstrap_difference(answerable, "hybrid", "hybrid+rerank"),
            },
            "latency_ms": {
                step: {"p50": percentile([r["ms"][step] for r in rows], 0.5), "p95": percentile([r["ms"][step] for r in rows], 0.95)}
                for step in ("embed", "bm25", "vector", "hybrid", "rerank")
            },
        },
    )

    tune, test = split(rows)
    signals = ("bm25", "vector", "hybrid", "rerank")

    def scores(kind: str, signal: str) -> list[float]:
        return [r["top_score"][signal] for r in rows if r["kind"] == kind]

    # The highest threshold that wrongly refuses at most 5% / 10% of answerable tuning questions.
    tuned = sorted(r["top_score"]["rerank"] for r in tune if r["kind"] == "answerable")
    thresholds = {f"tuned_to_{int(rate * 100)}pct_wrong_refusals": tuned[int(len(tuned) * rate)] for rate in (0.05, 0.10)}
    thresholds["configured"] = get_settings().reranker.min_relevance
    save_result(
        "no_answer",
        {
            "questions": {k: sum(r["kind"] == k for r in rows) for k in ("answerable", "held_out", "off_topic")},
            "separates_answerable_from_held_out_auroc": {s: auroc(scores("answerable", s), scores("held_out", s)) for s in signals},
            "separates_answerable_from_off_topic_auroc": {s: auroc(scores("answerable", s), scores("off_topic", s)) for s in signals},
            "share_refused_on_test_half": {
                name: {"threshold": round(t, 2), **refusal_rates(test, t)} for name, t in thresholds.items()
            },
        },
    )


async def access() -> None:
    """Every question as every user, in every mode: no result may be outside the user's groups."""
    from src.auth import readable_groups
    from src.config import get_settings
    from src.services.embeddings.factory import make_embeddings_client
    from src.services.opensearch.factory import make_opensearch_client

    search, embedder = make_opensearch_client(), make_embeddings_client(get_settings())
    corpus = load("corpus")
    sample = random.Random(SEED).sample(load("answerable"), 100)
    vectors = [await embedder.embed_query(q["question"]) for q in sample]
    result = {}
    for user, groups in USERS.items():
        allowed = set(readable_groups(groups))
        checked = leaks = short = filterless_leaks = filterless_total = 0
        for q, vector in zip(sample, vectors):
            for hits in (
                search.search_unified(q["question"], size=10, use_hybrid=False, groups=groups)["hits"],
                search.search_chunks_vector(vector, size=10, groups=groups)["hits"],
                search.search_unified(q["question"], vector, size=10, groups=groups)["hits"],
            ):
                checked += len(hits)
                # Judged by the assignment rule, not by what the index says about itself.
                leaks += sum(not allowed & set(groups_for(hit["arxiv_id"])) for hit in hits)
                short += len(hits) < 10
            # What the old query did: filter only the keyword half of hybrid search.
            old = keyword_only_filter(search, q["question"], vector, sorted(allowed))
            filterless_total += len(old)
            filterless_leaks += sum(not allowed & set(groups_for(paper)) for paper in old)
        result[user] = {
            "readable_papers": sum(bool(allowed & set(groups_for(p["id"]))) for p in corpus),
            "results_checked": checked,
            "leaked": leaks,
            "searches_with_fewer_than_10_results": short,
            "leaked_if_only_keyword_half_is_filtered": f"{filterless_leaks} of {filterless_total}",
        }
    save_result("access_control", {"questions": len(sample), "users": result})


def keyword_only_filter(search, question: str, vector: list[float], groups: list[str]) -> list[str]:
    from src.services.opensearch.index_config_hybrid import HYBRID_RRF_PIPELINE
    from src.services.opensearch.query_builder import QueryBuilder

    bm25 = QueryBuilder(query=question, search_chunks=True, groups=groups).build()["query"]
    body = {
        "size": 10,
        "_source": ["arxiv_id"],
        "query": {"hybrid": {"queries": [bm25, {"knn": {"embedding": {"vector": vector, "k": 100}}}], "pagination_depth": 100}},
    }
    response = search.client.search(index=search.index_name, body=body, params={"search_pipeline": HYBRID_RRF_PIPELINE["id"]})
    return [hit["_source"]["arxiv_id"] for hit in response["hits"]["hits"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["collect", "report", "access"])
    logging.disable(logging.INFO)
    step = parser.parse_args().step
    if step == "report":
        report()
    else:
        asyncio.run(collect() if step == "collect" else access())
