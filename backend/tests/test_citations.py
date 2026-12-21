"""Unit tests for prompt construction and inline [1], [2] citation extraction."""

from app.models.query import CitationSource
from app.services.citations import build_citation_prompt, extract_citations, format_context_block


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


def test_extract_citations_repeated_boundary_mixed_and_non_citation_brackets() -> None:
    """Citation parser deduplicates order, handles mixed groups, and ignores non-citations."""
    sources = _sample_sources()
    answer = (
        "[1] starts the answer. "
        "Repeated [1] keeps distinct offsets while [2, 99, 1] mixes valid/invalid. "
        "Non-citations [a], [1.5], [], [note 1], [1a], [ 1 ], and "
        "[docs](https://example.com) stay ignored. "
        "Duplicates [99] and adjacent [2][1]"
    )

    spans, cited_indices, invalid_indices = extract_citations(answer, sources)

    # First-seen order preserved and deduplicated for both valid and invalid indices
    assert cited_indices == [1, 2]
    assert invalid_indices == [99]

    # Spans: [1] at 0, [1] repeated, [2, 99, 1] produces two valid spans (2 and 1), [2], [1]
    assert [(s.citation_index, s.marker) for s in spans] == [
        (1, "[1]"),
        (1, "[1]"),
        (2, "[2, 99, 1]"),
        (1, "[2, 99, 1]"),
        (2, "[2]"),
        (1, "[1]"),
    ]
    assert spans[0].start_char == 0
    assert spans[0].end_char == 3
    assert spans[-1].end_char == len(answer)
    assert spans[1].start_char != spans[0].start_char
    for span in spans:
        assert answer[span.start_char : span.end_char] == span.marker


def test_extract_citations_empty_answer_or_empty_sources() -> None:
    """Empty answers yield empty results and answers with no sources mark all indices invalid."""
    sources = _sample_sources()
    assert extract_citations("", sources) == ([], [], [])
    assert extract_citations("Plain text without brackets.", sources) == ([], [], [])

    spans, cited, invalid = extract_citations("Claim [1] and [2].", [])
    assert spans == []
    assert cited == []
    assert invalid == [1, 2]


def test_format_context_block_omits_optional_metadata_when_absent() -> None:
    """format_context_block omits section/page tags when None and strips chunk content."""
    minimal_source = CitationSource(
        citation_index=1,
        chunk_id="c-min",
        document_id="doc-min",
        filename="plain.txt",
        content="   Trimmed body content.   \n",
        char_start=0,
        char_end=21,
        page_number=None,
        section_heading=None,
        rrf_score=0.02,
    )

    block = format_context_block([minimal_source])
    assert block == "[1] (file=plain.txt, chunk_id=c-min)\nTrimmed body content."
    assert "section=" not in block
    assert "page=" not in block
