"""What the LLM says when the answer is, or is not, in the knowledge base.

    uv run python -m evals.run_answers    # resumable; about 35 LLM calls, slow on a CPU

"before" is the original behaviour: always send the top 3 hybrid results to the model, with
the original prompt (kept in evals/original_prompt.txt), and show whatever it says. "after" is
the current pipeline; ``refused`` is what stops that answer from being shown, if anything.
Every answer is saved in full to evals/results/answers.json, to be read rather than only counted.
"""

import asyncio
import json
import logging
import random
import time

from evals.common import ALL_GROUPS, RESULTS_DIR, SEED
from evals.run_retrieval import RUNS_FILE, split

SAMPLE = {"answerable": 10, "held_out": 10, "off_topic": 5}
MODEL = "llama3.2:1b"
ORIGINAL_CLOSING = (
    "### Answer:\nProvide a natural, conversational response (not JSON) and cite sources using [arXiv:id] format.\n\n"
)


async def main() -> None:
    from src.config import get_settings
    from src.services.embeddings.factory import make_embeddings_client
    from src.services.ollama.factory import make_ollama_client
    from src.services.ollama.prompts import RAGPromptBuilder
    from src.services.opensearch.factory import make_opensearch_client
    from src.services.rag.service import LOW_RELEVANCE, refusal_reason

    logging.disable(logging.INFO)
    search, embedder, llm = make_opensearch_client(), make_embeddings_client(get_settings()), make_ollama_client()
    current, original = RAGPromptBuilder(), RAGPromptBuilder()
    original.system_prompt = (RESULTS_DIR.parent / "original_prompt.txt").read_text(encoding="utf-8").strip()

    _, test = split([json.loads(line) for line in RUNS_FILE.read_text(encoding="utf-8").splitlines()])
    rng = random.Random(SEED)
    sample = [r for kind, n in SAMPLE.items() for r in rng.sample([t for t in test if t["kind"] == kind], n)]

    out_file = RESULTS_DIR / "answers.json"
    answers = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else []
    done = {(a["question"], a["version"]) for a in answers}
    for row in sample:
        vector = await embedder.embed_query(row["question"])
        hits = search.search_unified(row["question"], vector, size=20, groups=ALL_GROUPS)["hits"]
        by_id = {hit["arxiv_id"]: hit for hit in hits}
        versions = {"before": (original, hits[:3])}
        if row["kind"] != "off_topic":  # the relevance check already stops those
            versions["after"] = (current, [by_id[i] for i in row["ranked"]["hybrid+rerank"][:3] if i in by_id])
        for version, (builder, chunks) in versions.items():
            if (row["question"], version) in done:
                continue
            started = time.monotonic()
            prompt = builder.create_rag_prompt(row["question"], chunks)
            if version == "before":
                prompt = prompt[: prompt.rindex("### Answer")] + ORIGINAL_CLOSING
            reply = await llm.generate(MODEL, prompt, options=llm.generation_options)
            text = reply["response"].strip()
            answers.append(
                {
                    "kind": row["kind"],
                    "version": version,
                    "question": row["question"],
                    "refused": None
                    if version == "before"
                    else LOW_RELEVANCE
                    if row["top_score"]["rerank"] < get_settings().reranker.min_relevance
                    else refusal_reason(text, prompt),
                    "relevance": round(row["top_score"]["rerank"], 2),
                    "seconds": round(time.monotonic() - started, 1),
                    "shown": [c["arxiv_id"] for c in chunks],
                    "answer": text,
                }
            )
            out_file.write_text(json.dumps(answers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(row["kind"], version, answers[-1]["seconds"], "s", repr(text[:90]), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
