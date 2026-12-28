# Notebooks

Seven short walkthroughs of the system, one part at a time. They use the application's own code and the running API.

| | Notebook | Shows |
|---|---|---|
| 1 | [Is everything running?](module1/notebook.ipynb) | tools, containers, health of each service |
| 2 | [From arXiv to the search index](module2/integration.ipynb) | fetching, reading PDFs, storing, indexing |
| 3 | [Keyword search](module3/opensearch.ipynb) | the index, access filter, OpenSearch query types |
| 4 | [Chunks, vectors and hybrid search](module4/hybrid_search.ipynb) | chunking, embeddings, rank fusion, relevance check |
| 5 | [Answering questions](module5/rag_system.ipynb) | answers, streaming, refusals, access, limits |
| 6 | [The answer cache](module6/cache_testing.ipynb) | what is cached, and for whom |
| 7 | [Conversations](module7/multi_turn_dialogue.ipynb) | follow-up questions, where history is kept |

Start the stack as the [main README](../README.md#quick-start) describes, then run `uv run jupyter notebook notebooks`. Do module 2 before the others: it stores and indexes 54 papers, including the ones the questions are about.

The saved outputs are from a laptop without a GPU, with local embeddings and the default `llama3.2:1b`. Your newest papers, and the model's wording, will differ.

The first saved answer in modules 5 and 7 is wrong: the paper shows that a diffusion model *can* repair code. It is kept as an example of what the 1B model gets wrong even when it is shown the right paper.
