"""TextChunker: word-window chunking and section-based chunking."""

import json

import pytest
from src.services.indexing.text_chunker import TextChunker


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


@pytest.fixture
def chunker() -> TextChunker:
    return TextChunker(chunk_size=50, overlap_size=10, min_chunk_size=10)


# ---------------------------------------------------------------------------
# Word-window chunking
# ---------------------------------------------------------------------------


def test_overlap_size_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=50, overlap_size=50)


@pytest.mark.parametrize("text", ["", "   \n "])
def test_empty_text_gives_no_chunks(chunker, text):
    assert chunker.chunk_text(text, "p", "1") == []


def test_text_below_minimum_is_one_chunk(chunker):
    chunks = chunker.chunk_text(words(5), "p", "1")

    assert len(chunks) == 1
    assert chunks[0].metadata.word_count == 5


def test_consecutive_chunks_share_exactly_the_overlap(chunker):
    chunks = chunker.chunk_text(words(200), "p", "1")

    for previous, current in zip(chunks, chunks[1:]):
        assert previous.text.split()[-10:] == current.text.split()[:10]


def test_every_word_is_covered_and_chunks_respect_size(chunker):
    text = words(237)
    chunks = chunker.chunk_text(text, "p", "1")

    covered = set()
    for chunk in chunks:
        assert chunk.metadata.word_count <= 50
        covered.update(chunk.text.split())
    assert covered == set(text.split())


def test_character_offsets_point_at_the_chunk_text(chunker):
    text = words(120)
    for chunk in chunker.chunk_text(text, "p", "1"):
        assert text[chunk.metadata.start_char : chunk.metadata.end_char] == chunk.text


def test_chunk_indices_are_sequential(chunker):
    chunks = chunker.chunk_text(words(200), "p", "1")

    assert [c.metadata.chunk_index for c in chunks] == list(range(len(chunks)))


# ---------------------------------------------------------------------------
# Section-based chunking
# ---------------------------------------------------------------------------


def section_chunks(sections, chunker=None, abstract="An abstract about something else entirely."):
    chunker = chunker or TextChunker(chunk_size=600, overlap_size=100, min_chunk_size=100)
    return chunker.chunk_paper(
        title="A Paper", abstract=abstract, full_text="fallback " * 300, arxiv_id="p", paper_id="1", sections=sections
    )


def test_medium_section_is_one_chunk_with_title_and_abstract_header():
    chunks = section_chunks({"Method": words(300, "m")})

    assert len(chunks) == 1
    assert chunks[0].text.startswith("A Paper\n\nAbstract: ")
    assert "Section: Method" in chunks[0].text
    assert chunks[0].metadata.section_title == "Method"


def test_large_section_is_split_into_parts():
    chunks = section_chunks({"Experiments": words(1500, "e")})

    assert len(chunks) > 1
    assert all("(Part" in c.metadata.section_title for c in chunks)
    assert all(c.text.startswith("A Paper\n\nAbstract: ") for c in chunks)


def test_small_sections_are_combined():
    chunks = section_chunks({"Setup": words(60, "s"), "Results": words(60, "r"), "Method": words(300, "m")})

    combined = [c for c in chunks if "Setup" in (c.metadata.section_title or "")]
    assert combined and "Results" in combined[0].metadata.section_title


def test_chunk_indices_are_unique_across_section_strategies():
    """Chunk IDs in the search index are derived from chunk_index."""
    chunks = section_chunks(
        {"Intro": words(50, "a"), "Method": words(300, "b"), "Experiments": words(1500, "c"), "Notes": words(40, "d")}
    )

    indices = [c.metadata.chunk_index for c in chunks]
    assert len(indices) == len(set(indices))


@pytest.mark.parametrize("title", ["Authors", "Affiliations", "arXiv preprint", "Content", "Email:"])
def test_metadata_sections_are_dropped(title):
    chunks = section_chunks({title: words(300, "x"), "Method": words(300, "m")})

    assert [c.metadata.section_title for c in chunks] == ["Method"]


@pytest.mark.parametrize("title", ["Data", "Loss", "Proof", "Content Moderation", "Author Profiling Results"])
def test_real_sections_with_short_or_metadata_like_titles_are_kept(title):
    """Regression: titles under 5 characters, or containing "content"/"author",
    were dropped, so those sections never reached the search index."""
    chunks = section_chunks({title: words(300, "x")})

    assert [c.metadata.section_title for c in chunks] == [title]


def test_section_repeating_the_abstract_is_dropped():
    abstract = words(40, "abs")
    chunks = section_chunks({"Abstract copy": abstract, "Method": words(300, "m")}, abstract=abstract)

    assert [c.metadata.section_title for c in chunks] == ["Method"]


@pytest.mark.parametrize(
    "sections",
    [
        [{"title": "Method", "content": words(300, "m")}],
        json.dumps([{"title": "Method", "content": words(300, "m")}]),
        json.dumps({"Method": words(300, "m")}),
    ],
)
def test_sections_accepted_as_list_or_json(sections):
    assert [c.metadata.section_title for c in section_chunks(sections)] == ["Method"]


def test_falls_back_to_word_chunking_without_usable_sections():
    chunks = section_chunks({"Authors": "Ada Lovelace, ada@example.com"})

    assert chunks and all(c.metadata.section_title is None for c in chunks)
