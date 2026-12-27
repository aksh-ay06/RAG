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

The saved outputs are from a laptop without a GPU, with local embeddings and the default `llama3.2:1b`. For modules 5 to 7, Redis was replaced by a small in-memory stand-in. Your newest papers, and the model's wording, will differ.
