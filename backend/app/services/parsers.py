"""Format-specific document parsers and metadata extractors (PDF, Markdown, TXT)."""

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.models.document import DocumentFormat


class DocumentIngestionError(Exception):
    """Base error raised during document parsing or ingestion."""


class UnsupportedFormatError(DocumentIngestionError):
    """Raised when a document's format is not PDF, Markdown, or TXT."""


class DocumentParseError(DocumentIngestionError):
    """Raised when a document cannot be decoded or contains no usable text."""


@dataclass(frozen=True)
class TextSegment:
    """Contiguous span of normalized text associated with structural metadata."""

    text: str
    char_start: int
    char_end: int
    page_number: int | None = None
    section_heading: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized text and extracted structural/bibliographic metadata."""

    format: DocumentFormat
    text: str
    segments: list[TextSegment] = field(default_factory=list)
    title: str | None = None
    author: str | None = None
    page_count: int | None = None
    headings: list[str] = field(default_factory=list)
    frontmatter: dict[str, str] = field(default_factory=dict)


_EXTENSION_MAP: dict[str, DocumentFormat] = {
    ".pdf": DocumentFormat.PDF,
    ".md": DocumentFormat.MARKDOWN,
    ".markdown": DocumentFormat.MARKDOWN,
    ".txt": DocumentFormat.TXT,
}

_MIME_MAP: dict[str, DocumentFormat] = {
    "application/pdf": DocumentFormat.PDF,
    "text/markdown": DocumentFormat.MARKDOWN,
    "text/x-markdown": DocumentFormat.MARKDOWN,
    "text/plain": DocumentFormat.TXT,
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---(?:\n+|\Z)", re.DOTALL)


def detect_document_format(filename: str, content_type: str | None = None) -> DocumentFormat:
    """Infer document format from filename extension or MIME content type."""
    suffix = Path(filename).suffix.lower()
    if suffix:
        fmt = _EXTENSION_MAP.get(suffix)
        if fmt is None:
            raise UnsupportedFormatError(
                f"Unsupported file extension '{suffix}'. Allowed: .pdf, .md, .markdown, .txt"
            )
        return fmt

    if content_type:
        mime = content_type.split(";", maxsplit=1)[0].strip().lower()
        fmt = _MIME_MAP.get(mime)
        if fmt is not None:
            return fmt

    raise UnsupportedFormatError(
        "Unable to determine document format. Provide a .pdf, .md, or .txt file."
    )


def _normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _decode_utf8_text(raw_bytes: bytes) -> str:
    """Decode text bytes as UTF-8, rejecting binary payloads."""
    if b"\x00" in raw_bytes:
        raise DocumentParseError("Binary content detected in text document.")
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentParseError("Document must be valid UTF-8 text.") from exc


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract optional YAML-style key-value frontmatter from Markdown text."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text

    frontmatter: dict[str, str] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, raw_value = stripped.split(":", maxsplit=1)
        clean_key = key.strip()
        clean_value = raw_value.strip().strip("\"'")
        if clean_key and clean_value:
            frontmatter[clean_key] = clean_value

    body = text[match.end() :]
    return frontmatter, body


def _parse_txt(raw_bytes: bytes) -> ParsedDocument:
    """Parse plain UTF-8 text document into normalized text and single segment."""
    decoded = _decode_utf8_text(raw_bytes)
    normalized = _normalize_text(decoded)
    if not normalized:
        raise DocumentParseError("Document contains no extractable text.")

    segment = TextSegment(text=normalized, char_start=0, char_end=len(normalized))
    return ParsedDocument(
        format=DocumentFormat.TXT,
        text=normalized,
        segments=[segment],
    )


def _parse_markdown(raw_bytes: bytes) -> ParsedDocument:
    """Parse Markdown document, extracting frontmatter, headings, and section segments."""
    decoded = _normalize_text(_decode_utf8_text(raw_bytes))
    frontmatter, body = _parse_frontmatter(decoded)
    normalized_body = _normalize_text(body)
    if not normalized_body:
        raise DocumentParseError("Markdown document contains no extractable body text.")

    headings: list[str] = []
    first_h1: str | None = None
    segments: list[TextSegment] = []

    current_heading: str | None = None
    segment_start = 0
    cursor = 0
    in_fence = False

    lines = normalized_body.split("\n")
    for idx, line in enumerate(lines):
        line_len = len(line)
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                hashes, heading_text = heading_match.groups()
                clean_heading = heading_text.strip()
                headings.append(clean_heading)
                if first_h1 is None and len(hashes) == 1:
                    first_h1 = clean_heading

                if cursor > segment_start:
                    seg_text = normalized_body[segment_start:cursor]
                    if seg_text.strip():
                        segments.append(
                            TextSegment(
                                text=seg_text,
                                char_start=segment_start,
                                char_end=cursor,
                                section_heading=current_heading,
                            )
                        )
                current_heading = clean_heading
                segment_start = cursor

        cursor += line_len + (1 if idx < len(lines) - 1 else 0)

    if cursor > segment_start:
        seg_text = normalized_body[segment_start:cursor]
        if seg_text.strip():
            segments.append(
                TextSegment(
                    text=seg_text,
                    char_start=segment_start,
                    char_end=cursor,
                    section_heading=current_heading,
                )
            )

    title = frontmatter.get("title") or first_h1
    author = frontmatter.get("author")

    return ParsedDocument(
        format=DocumentFormat.MARKDOWN,
        text=normalized_body,
        segments=segments,
        title=title,
        author=author,
        headings=headings,
        frontmatter=frontmatter,
    )


def _clean_pdf_meta_value(value: object) -> str | None:
    """Convert raw PDF metadata field to a clean non-empty string or None."""
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _parse_pdf(raw_bytes: bytes) -> ParsedDocument:
    """Parse PDF document per page, extracting PDF metadata and page-mapped segments."""
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except (PdfReadError, Exception) as exc:
        raise DocumentParseError(f"Failed to read PDF document: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except Exception as exc:
            raise DocumentParseError("Encrypted PDF documents are not supported.") from exc
        if decrypt_result == 0:
            raise DocumentParseError("Encrypted PDF documents are not supported.")

    page_count = len(reader.pages)
    if page_count == 0:
        raise DocumentParseError("PDF document contains no pages.")

    raw_meta = reader.metadata
    title = _clean_pdf_meta_value(raw_meta.get("/Title") if raw_meta else None)
    author = _clean_pdf_meta_value(raw_meta.get("/Author") if raw_meta else None)

    page_texts: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            extracted = page.extract_text() or ""
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to extract text from PDF page {page_num}: {exc}"
            ) from exc
        normalized_page = _normalize_text(extracted)
        if normalized_page:
            page_texts.append((page_num, normalized_page))

    if not page_texts:
        raise DocumentParseError("PDF document contains no extractable text.")

    parts: list[str] = []
    segments: list[TextSegment] = []
    cursor = 0
    for idx, (page_num, page_text) in enumerate(page_texts):
        if idx > 0:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(page_text)
        cursor += len(page_text)
        segments.append(
            TextSegment(
                text=page_text,
                char_start=start,
                char_end=cursor,
                page_number=page_num,
            )
        )

    full_text = "".join(parts)
    return ParsedDocument(
        format=DocumentFormat.PDF,
        text=full_text,
        segments=segments,
        title=title,
        author=author,
        page_count=page_count,
    )


def parse_document(
    raw_bytes: bytes,
    filename: str,
    content_type: str | None = None,
) -> ParsedDocument:
    """Parse raw uploaded bytes into normalized text, segments, and metadata."""
    if not raw_bytes:
        raise DocumentParseError("Uploaded file is empty.")

    fmt = detect_document_format(filename=filename, content_type=content_type)
    if fmt == DocumentFormat.PDF:
        return _parse_pdf(raw_bytes)
    if fmt == DocumentFormat.MARKDOWN:
        return _parse_markdown(raw_bytes)
    return _parse_txt(raw_bytes)
