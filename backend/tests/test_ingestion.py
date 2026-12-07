"""Unit tests for document parsers, metadata extraction, and overlapping semantic chunking."""

import pytest

from app.models.document import DocumentFormat
from app.services.chunking import ChunkingConfig, chunk_document
from app.services.parsers import (
    DocumentParseError,
    UnsupportedFormatError,
    detect_document_format,
    parse_document,
)


def build_test_pdf(
    pages: list[str],
    title: str | None = None,
    author: str | None = None,
) -> bytes:
    """Build a minimal valid PDF binary with real text streams and Info metadata."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")  # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for page_text in pages:
        escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        content_id = add_obj(
            b"<< /Length "
            + str(len(stream_data)).encode("ascii")
            + b" >>\nstream\n"
            + stream_data
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    info_id: int | None = None
    if title or author:
        info_entries: list[str] = []
        if title:
            info_entries.append(f"/Title ({title})")
        if author:
            info_entries.append(f"/Author ({author})")
        info_id = add_obj(f"<< {' '.join(info_entries)} >>".encode("latin-1"))

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_offset = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    info_ref = f" /Info {info_id} 0 R" if info_id is not None else ""
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R{info_ref} >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def test_detect_document_format_from_extension_and_mime() -> None:
    """Format detection resolves extensions first and falls back to MIME types."""
    assert detect_document_format("notes.txt") == DocumentFormat.TXT
    assert detect_document_format("guide.MD") == DocumentFormat.MARKDOWN
    assert detect_document_format("spec.markdown") == DocumentFormat.MARKDOWN
    assert detect_document_format("paper.pdf") == DocumentFormat.PDF
    assert detect_document_format("blob", "application/pdf") == DocumentFormat.PDF
    assert detect_document_format("blob", "text/markdown; charset=utf-8") == DocumentFormat.MARKDOWN

    with pytest.raises(UnsupportedFormatError):
        detect_document_format("image.png", "image/png")


def test_parse_txt_normalizes_and_rejects_binary() -> None:
    """TXT parser normalizes CRLF and rejects null bytes or non-UTF8 payloads."""
    parsed = parse_document(b"Line one.\r\n\r\n\r\nLine two.\r\n", "readme.txt")
    assert parsed.format == DocumentFormat.TXT
    assert parsed.text == "Line one.\n\nLine two."
    assert len(parsed.segments) == 1
    assert parsed.segments[0].char_start == 0
    assert parsed.segments[0].char_end == len(parsed.text)

    with pytest.raises(DocumentParseError):
        parse_document(b"hello\x00world", "bad.txt")

    with pytest.raises(DocumentParseError):
        parse_document(b"\xff\xfe\x00", "bad.txt")


def test_parse_markdown_extracts_frontmatter_and_headings() -> None:
    """Markdown parser extracts frontmatter, headings, and ignores fenced code comments."""
    md = (
        b"---\n"
        b'title: "RAG Architecture"\n'
        b"author: Ada Lovelace\n"
        b"---\n\n"
        b"# Overview\n"
        b"Intro paragraph.\n\n"
        b"```python\n"
        b"# Not a heading inside code fence\n"
        b"x = 1\n"
        b"```\n\n"
        b"## Retrieval\n"
        b"Hybrid search combines dense vectors and BM25.\n"
    )

    parsed = parse_document(md, "arch.md")
    assert parsed.format == DocumentFormat.MARKDOWN
    assert parsed.title == "RAG Architecture"
    assert parsed.author == "Ada Lovelace"
    assert parsed.frontmatter == {"title": "RAG Architecture", "author": "Ada Lovelace"}
    assert parsed.headings == ["Overview", "Retrieval"]
    assert len(parsed.segments) == 2
    assert parsed.segments[0].section_heading == "Overview"
    assert parsed.segments[1].section_heading == "Retrieval"
    assert "Not a heading" not in parsed.headings


def test_parse_pdf_extracts_pages_and_metadata() -> None:
    """PDF parser extracts per-page segments, page count, and document metadata."""
    pdf_bytes = build_test_pdf(
        pages=[
            "Page one introduces hybrid retrieval.",
            "Page two covers evaluation metrics.",
        ],
        title="EvalLens Whitepaper",
        author="Jane Researcher",
    )

    parsed = parse_document(pdf_bytes, "whitepaper.pdf", "application/pdf")
    assert parsed.format == DocumentFormat.PDF
    assert parsed.page_count == 2
    assert parsed.title == "EvalLens Whitepaper"
    assert parsed.author == "Jane Researcher"
    assert len(parsed.segments) == 2
    assert parsed.segments[0].page_number == 1
    assert parsed.segments[1].page_number == 2
    assert "Page one introduces hybrid retrieval." in parsed.text
    assert "Page two covers evaluation metrics." in parsed.text


def test_parse_rejects_corrupt_or_empty_documents() -> None:
    """Parsers raise DocumentParseError on empty payloads or malformed PDFs."""
    with pytest.raises(DocumentParseError):
        parse_document(b"", "empty.txt")

    with pytest.raises(DocumentParseError):
        parse_document(b"   \n\n  ", "blank.md")

    with pytest.raises(DocumentParseError):
        parse_document(b"%PDF-1.4\nnot-really-a-pdf", "corrupt.pdf")


def test_chunk_document_semantic_overlap_and_exact_offsets() -> None:
    """Chunker preserves exact text slices, sentence boundaries, and semantic overlap."""
    sentences = [
        f"Sentence {idx} discusses retrieval evaluation metrics and groundedness."
        for idx in range(1, 13)
    ]
    md_text = "# Section One\n" + " ".join(sentences[:6]) + "\n\n# Section Two\n" + " ".join(
        sentences[6:]
    )
    parsed = parse_document(md_text.encode("utf-8"), "metrics.md")

    config = ChunkingConfig(chunk_size=260, chunk_overlap=80)
    chunks = chunk_document("doc_test", "metrics.md", parsed, config=config)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.id == f"doc_test:chunk:{idx}"
        assert chunk.metadata.chunk_index == idx
        assert len(chunk.content) <= 260
        assert chunk.metadata.token_count > 0
        # Exact character provenance invariant for citation highlighting
        assert (
            parsed.text[chunk.metadata.char_start : chunk.metadata.char_end] == chunk.content
        )

    # Verify adjacent chunks actually overlap on shared boundary text
    overlap_found = False
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        if curr.metadata.char_start < prev.metadata.char_end:
            overlap_found = True
            shared = parsed.text[curr.metadata.char_start : prev.metadata.char_end]
            assert shared in prev.content
            assert shared in curr.content
    assert overlap_found is True
    assert chunks[0].metadata.section_heading == "Section One"
    assert chunks[-1].metadata.section_heading == "Section Two"


def test_chunking_config_validation() -> None:
    """ChunkingConfig rejects non-positive chunk_size or overlap >= chunk_size."""
    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=200, chunk_overlap=-1)
    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=200, chunk_overlap=200)
