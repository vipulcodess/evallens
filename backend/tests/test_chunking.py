"""Comprehensive unit tests for semantic chunking, provenance resolution, and edge cases."""

import pytest

from app.models.document import DocumentFormat
from app.services.chunking import (
    ChunkingConfig,
    _resolve_chunk_provenance,
    _trim_span,
    chunk_document,
)
from app.services.parsers import ParsedDocument, TextSegment, parse_document


def test_trim_span_handles_whitespace_and_empty_slices() -> None:
    """_trim_span trims surrounding whitespace and returns None for blank slices."""
    sample = "   alpha beta  \n\t "
    assert _trim_span(sample, 0, len(sample)) == (3, 13)
    assert sample[3:13] == "alpha beta"
    assert _trim_span(sample, 0, 3) is None
    assert _trim_span(sample, 13, len(sample)) is None
    assert _trim_span(sample, 5, 5) is None


def test_chunk_document_returns_empty_for_blank_or_whitespace_text() -> None:
    """Blank or whitespace-only parsed documents produce zero chunks."""
    for blank in ("", "   \n\t\n  "):
        parsed = ParsedDocument(format=DocumentFormat.TXT, text=blank, segments=[])
        assert chunk_document("doc_empty", "empty.txt", parsed) == []


def test_chunk_document_single_chunk_and_metadata_propagation() -> None:
    """Short documents fit in one chunk and propagate bibliographic metadata."""
    md = (
        "---\n"
        'title: "Chunking Spec"\n'
        "author: Grace Hopper\n"
        "---\n\n"
        "# Introduction\n"
        "Single short paragraph explaining deterministic chunking."
    )
    parsed = parse_document(md.encode("utf-8"), "spec.md")
    chunks = chunk_document(
        "doc_single",
        "spec.md",
        parsed,
        config=ChunkingConfig(chunk_size=500, chunk_overlap=100),
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.id == "doc_single:chunk:0"
    assert chunk.document_id == "doc_single"
    assert chunk.content == parsed.text
    assert chunk.metadata.chunk_index == 0
    assert chunk.metadata.char_start == 0
    assert chunk.metadata.char_end == len(parsed.text)
    assert chunk.metadata.title == "Chunking Spec"
    assert chunk.metadata.author == "Grace Hopper"
    assert chunk.metadata.section_heading == "Introduction"
    assert chunk.metadata.format == DocumentFormat.MARKDOWN


def test_chunk_document_zero_overlap_has_disjoint_adjacent_spans() -> None:
    """With chunk_overlap=0, consecutive chunks never overlap and cover all sentences."""
    sentences = [f"Sentence {idx} verifies non-overlapping splitting." for idx in range(1, 11)]
    text = " ".join(sentences)
    parsed = ParsedDocument(
        format=DocumentFormat.TXT,
        text=text,
        segments=[TextSegment(text=text, char_start=0, char_end=len(text))],
    )

    chunks = chunk_document(
        "doc_zero",
        "zero.txt",
        parsed,
        config=ChunkingConfig(chunk_size=120, chunk_overlap=0),
    )

    assert len(chunks) >= 3
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert curr.metadata.char_start >= prev.metadata.char_end
    for chunk in chunks:
        assert parsed.text[chunk.metadata.char_start : chunk.metadata.char_end] == chunk.content
        assert len(chunk.content) <= 120

    reconstructed = " ".join(c.content for c in chunks)
    for sent in sentences:
        assert sent in reconstructed


def test_chunk_document_word_fallback_for_long_punctuation_free_sentence() -> None:
    """A long sentence without sentence-ending punctuation splits cleanly on word boundaries."""
    words = [f"token{idx:02d}" for idx in range(30)]
    text = " ".join(words)
    parsed = ParsedDocument(
        format=DocumentFormat.TXT,
        text=text,
        segments=[TextSegment(text=text, char_start=0, char_end=len(text))],
    )

    chunks = chunk_document(
        "doc_words",
        "words.txt",
        parsed,
        config=ChunkingConfig(chunk_size=60, chunk_overlap=18),
    )

    assert len(chunks) >= 4
    for chunk in chunks:
        assert len(chunk.content) <= 60
        assert parsed.text[chunk.metadata.char_start : chunk.metadata.char_end] == chunk.content
        # Every space-delimited piece inside a chunk must be a complete word.
        assert all(part in words for part in chunk.content.split())

    covered_words = {word for chunk in chunks for word in chunk.content.split()}
    assert covered_words == set(words)


def test_chunk_document_hard_splits_oversized_unspaced_token() -> None:
    """A single unspaced token exceeding chunk_size falls back to hard char splits."""
    blob = "A" * 250
    parsed = ParsedDocument(
        format=DocumentFormat.TXT,
        text=blob,
        segments=[TextSegment(text=blob, char_start=0, char_end=len(blob))],
    )

    chunks = chunk_document(
        "doc_blob",
        "blob.txt",
        parsed,
        config=ChunkingConfig(chunk_size=80, chunk_overlap=20),
    )

    assert len(chunks) == 4
    assert [len(c.content) for c in chunks] == [80, 80, 80, 10]
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata.chunk_index == idx
        assert parsed.text[chunk.metadata.char_start : chunk.metadata.char_end] == chunk.content
        assert chunk.metadata.token_count == 1


def test_chunk_document_forward_progress_with_high_overlap_ratio() -> None:
    """Near-maximal chunk_overlap still makes strict forward progress without infinite loops."""
    sentences = [f"Unit {i} checks stride monotonicity." for i in range(12)]
    text = " ".join(sentences)
    parsed = ParsedDocument(
        format=DocumentFormat.TXT,
        text=text,
        segments=[TextSegment(text=text, char_start=0, char_end=len(text))],
    )

    chunks = chunk_document(
        "doc_high_overlap",
        "stride.txt",
        parsed,
        config=ChunkingConfig(chunk_size=90, chunk_overlap=89),
    )

    assert len(chunks) >= 3
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert curr.metadata.char_start > prev.metadata.char_start
        assert curr.metadata.char_end >= prev.metadata.char_end
    assert chunks[0].metadata.char_start == 0
    assert chunks[-1].metadata.char_end == len(text)


def test_resolve_chunk_provenance_selects_dominant_page_and_first_heading() -> None:
    """Provenance picks the page with largest char overlap and first overlapping heading."""
    segments = [
        TextSegment(
            text="Intro",
            char_start=0,
            char_end=30,
            page_number=1,
            section_heading="Overview",
        ),
        TextSegment(
            text="Body",
            char_start=32,
            char_end=140,
            page_number=2,
            section_heading="Details",
        ),
        TextSegment(
            text="Tail",
            char_start=142,
            char_end=200,
            page_number=3,
            section_heading="Appendix",
        ),
    ]

    # Spans 20 chars of page 1 (10..30) and 48 chars of page 2 (32..80) -> page 2 wins,
    # while first overlapping heading is "Overview".
    page, heading = _resolve_chunk_provenance(10, 80, segments)
    assert page == 2
    assert heading == "Overview"

    # Spans strictly within page 3 -> page 3 and "Appendix".
    page_3, heading_3 = _resolve_chunk_provenance(150, 190, segments)
    assert page_3 == 3
    assert heading_3 == "Appendix"

    # Empty segments list yields (None, None).
    assert _resolve_chunk_provenance(0, 10, []) == (None, None)


def test_chunk_document_unicode_and_multiparagraph_exact_offsets() -> None:
    """Unicode characters (accents, CJK, symbols) preserve exact Python string slice offsets."""
    text = (
        "Café architecture uses β-scaling for dense vectors.\n\n"
        "日本語のテスト文です。ハイブリッド検索はBM25と密ベクトルを統合します。\n\n"
        "Résumé provenance keeps exact UTF-16/Unicode character offsets intact."
    )
    parsed = parse_document(text.encode("utf-8"), "unicode.txt")
    chunks = chunk_document(
        "doc_uni",
        "unicode.txt",
        parsed,
        config=ChunkingConfig(chunk_size=70, chunk_overlap=20),
    )

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.content) <= 70
        assert parsed.text[chunk.metadata.char_start : chunk.metadata.char_end] == chunk.content
        assert chunk.content == chunk.content.strip()


def test_chunking_config_rejects_invalid_bounds() -> None:
    """ChunkingConfig enforces positive chunk_size and 0 <= chunk_overlap < chunk_size."""
    with pytest.raises(ValueError, match="chunk_size"):
        ChunkingConfig(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError, match="chunk_size"):
        ChunkingConfig(chunk_size=-10, chunk_overlap=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        ChunkingConfig(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError, match="strictly less"):
        ChunkingConfig(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError, match="strictly less"):
        ChunkingConfig(chunk_size=100, chunk_overlap=150)
