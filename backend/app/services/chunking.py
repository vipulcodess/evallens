"""Overlapping semantic text chunking with exact character offset provenance."""

import re
from dataclasses import dataclass

from app.models.document import ChunkMetadata, DocumentChunk
from app.services.parsers import ParsedDocument, TextSegment

_SEPARATOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n\n+"),
    re.compile(r"\n+"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r"\s+"),
)
_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for overlapping semantic chunking."""

    chunk_size: int = 800
    chunk_overlap: int = 150

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading and trailing whitespace inside [start, end) and return None if empty."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _split_span_by_pattern(
    text: str, start: int, end: int, pattern: re.Pattern[str]
) -> list[tuple[int, int]]:
    """Split text[start:end] on separator matches while preserving exact trimmed spans."""
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in pattern.finditer(text, start, end):
        trimmed = _trim_span(text, cursor, match.start())
        if trimmed is not None:
            spans.append(trimmed)
        cursor = match.end()

    tail = _trim_span(text, cursor, end)
    if tail is not None:
        spans.append(tail)
    return spans


def _split_into_atomic_units(
    text: str,
    start: int,
    end: int,
    max_unit_size: int,
    level: int = 0,
) -> list[tuple[int, int]]:
    """Recursively split text[start:end] into semantic units bounded by max_unit_size.

    Splits down to sentence boundaries so adjacent chunks can overlap on full
    sentences rather than skipping overlap when paragraphs are large.
    """
    trimmed = _trim_span(text, start, end)
    if trimmed is None:
        return []
    t_start, t_end = trimmed

    # Split through paragraph -> line -> sentence levels (levels 0..2) so overlap
    # operates cleanly at sentence granularity, then fall back to word/hard split
    # only if a unit still exceeds max_unit_size.
    if level <= 2:
        pieces = _split_span_by_pattern(text, t_start, t_end, _SEPARATOR_PATTERNS[level])
        if len(pieces) > 1 or level < 2:
            units: list[tuple[int, int]] = []
            for p_start, p_end in pieces:
                units.extend(
                    _split_into_atomic_units(text, p_start, p_end, max_unit_size, level + 1)
                )
            return units

    if (t_end - t_start) <= max_unit_size:
        return [(t_start, t_end)]

    if level < len(_SEPARATOR_PATTERNS):
        pieces = _split_span_by_pattern(text, t_start, t_end, _SEPARATOR_PATTERNS[level])
        if len(pieces) > 1:
            units = []
            for p_start, p_end in pieces:
                units.extend(
                    _split_into_atomic_units(text, p_start, p_end, max_unit_size, level + 1)
                )
            return units
        return _split_into_atomic_units(text, t_start, t_end, max_unit_size, level + 1)

    # Hard character split fallback for single unspaced tokens exceeding max_unit_size.
    hard_units: list[tuple[int, int]] = []
    pos = t_start
    while pos < t_end:
        next_pos = min(pos + max_unit_size, t_end)
        hard_units.append((pos, next_pos))
        pos = next_pos
    return hard_units


def _resolve_chunk_provenance(
    char_start: int,
    char_end: int,
    segments: list[TextSegment],
) -> tuple[int | None, str | None]:
    """Find primary page_number and section_heading for a chunk span."""
    if not segments:
        return None, None

    best_overlap = -1
    primary_page: int | None = None
    first_heading: str | None = None

    for seg in segments:
        overlap = min(char_end, seg.char_end) - max(char_start, seg.char_start)
        if overlap > 0:
            if seg.page_number is not None and overlap > best_overlap:
                best_overlap = overlap
                primary_page = seg.page_number
            if first_heading is None and seg.section_heading is not None:
                first_heading = seg.section_heading

    return primary_page, first_heading


def _select_overlap_start(
    units: list[tuple[int, int]],
    chunk_start_idx: int,
    chunk_end_idx: int,
    config: ChunkingConfig,
) -> int:
    """Choose the starting unit index for the next chunk to achieve semantic overlap."""
    if config.chunk_overlap == 0 or chunk_end_idx >= len(units):
        return chunk_end_idx

    next_unit_end = units[chunk_end_idx][1]
    prev_chunk_end = units[chunk_end_idx - 1][1]

    candidate_idx = chunk_end_idx
    idx = chunk_end_idx - 1
    # Keep at least one unit of forward progress (idx > chunk_start_idx).
    while idx > chunk_start_idx:
        candidate_start = units[idx][0]
        if (next_unit_end - candidate_start) > config.chunk_size:
            break
        candidate_idx = idx
        if (prev_chunk_end - candidate_start) >= config.chunk_overlap:
            break
        idx -= 1

    return candidate_idx


def chunk_document(
    document_id: str,
    filename: str,
    parsed: ParsedDocument,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Split a parsed document into overlapping semantic chunks with metadata."""
    cfg = config or ChunkingConfig()
    text = parsed.text
    units = _split_into_atomic_units(text, 0, len(text), cfg.chunk_size)
    if not units:
        return []

    chunks: list[DocumentChunk] = []
    start_idx = 0
    chunk_index = 0

    while start_idx < len(units):
        char_start = units[start_idx][0]
        end_idx = start_idx + 1
        while end_idx < len(units) and (units[end_idx][1] - char_start) <= cfg.chunk_size:
            end_idx += 1

        char_end = units[end_idx - 1][1]
        content = text[char_start:char_end]
        page_number, section_heading = _resolve_chunk_provenance(
            char_start=char_start,
            char_end=char_end,
            segments=parsed.segments,
        )
        token_count = len(_WORD_RE.findall(content))

        chunks.append(
            DocumentChunk(
                id=f"{document_id}:chunk:{chunk_index}",
                document_id=document_id,
                content=content,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    filename=filename,
                    format=parsed.format,
                    chunk_index=chunk_index,
                    char_start=char_start,
                    char_end=char_end,
                    token_count=token_count,
                    page_number=page_number,
                    section_heading=section_heading,
                    title=parsed.title,
                    author=parsed.author,
                ),
            )
        )

        chunk_index += 1
        next_start = _select_overlap_start(units, start_idx, end_idx, cfg)
        start_idx = next_start if next_start > start_idx else end_idx

    return chunks
