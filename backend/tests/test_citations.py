"""Unit tests for prompt construction and inline [1], [2] citation extraction."""

from app.models.query import CitationSource
from app.services.citations import build_citation_prompt, extract_citations


def _sample_sources() -> list[CitationSource]:
    return [
        CitationSource(
            citation_index=1,
            chunk_id="chunk-a",
            document_id="doc-1",
            filename="architecture.md",
            content="Reciprocal Rank Fusion combines dense vectors and BM25 rankings.",
            char_start=0,
            char_end=64,
            page_number=1,
            section_heading="Hybrid Search",
            rrf_score=0.032,
        ),
        CitationSource(
            citation_index=2,
            chunk_id="chunk-b",
            document_id="doc-1",
            filename="architecture.md",
            content="Cross-interaction reranking refines the top candidate pool.",
            char_start=65,
            char_end=124,
            page_number=2,
            section_heading="Reranking",
            rrf_score=0.029,
        ),
    ]


def test_build_citation_prompt_formats_numbered_sources_and_query() -> None:
    """Prompt messages include numbered [1], [2] context blocks and metadata."""
    sources = _sample_sources()
    messages = build_citation_prompt("How does retrieval work?", sources)

    assert len(messages) == 2
    assert messages[0].role == "system"
    assert "[1]" in messages[0].content
    assert messages[1].role == "user"
    assert "[1] (file=architecture.md, chunk_id=chunk-a, section=Hybrid Search, page=1)" in (
        messages[1].content
    )
    assert "[2] (file=architecture.md, chunk_id=chunk-b, section=Reranking, page=2)" in (
        messages[1].content
    )
    assert "Question: How does retrieval work?" in messages[1].content


def test_extract_citations_maps_valid_and_invalid_inline_references() -> None:
    """Inline [1], [2], and grouped [1, 2] markers resolve to exact spans and chunk IDs."""
    sources = _sample_sources()
    answer = (
        "RRF merges dense and BM25 rankings [1]. "
        "Reranking then refines candidates [2] after fusion [1, 2], "
        "while unsupported claims [9] or [0] are flagged."
    )

    spans, cited_indices, invalid_indices = extract_citations(answer, sources)

    assert cited_indices == [1, 2]
    assert invalid_indices == [9, 0]
    assert len(spans) == 4

    assert spans[0].citation_index == 1
    assert spans[0].chunk_id == "chunk-a"
    assert answer[spans[0].start_char : spans[0].end_char] == "[1]"

    assert spans[1].citation_index == 2
    assert spans[1].chunk_id == "chunk-b"
    assert answer[spans[1].start_char : spans[1].end_char] == "[2]"

    assert spans[2].citation_index == 1
    assert spans[3].citation_index == 2
    assert answer[spans[2].start_char : spans[2].end_char] == "[1, 2]"
