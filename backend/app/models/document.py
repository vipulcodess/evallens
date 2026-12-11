"""Schemas for document ingestion, semantic chunking, and metadata."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class DocumentFormat(StrEnum):
    """Supported document formats for ingestion."""

    PDF = "pdf"
    MARKDOWN = "markdown"
    TXT = "txt"


class ChunkMetadata(BaseModel):
    """Provenance and structural metadata attached to each chunk."""

    document_id: str
    filename: str
    format: DocumentFormat
    chunk_index: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    token_count: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    section_heading: str | None = None
    title: str | None = None
    author: str | None = None


class DocumentChunk(BaseModel):
    """A single semantically bounded text chunk with provenance metadata."""

    id: str
    document_id: str
    content: str
    metadata: ChunkMetadata


class DocumentMetadata(BaseModel):
    """Extracted metadata describing an ingested document."""

    filename: str
    format: DocumentFormat
    size_bytes: int = Field(ge=0)
    content_hash: str
    title: str | None = None
    author: str | None = None
    page_count: int | None = Field(default=None, ge=1)
    word_count: int = Field(ge=0)
    char_count: int = Field(ge=0)
    headings: list[str] = Field(default_factory=list)
    frontmatter: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DocumentRecord(BaseModel):
    """Complete stored representation of an ingested document and its chunks."""

    id: str
    corpus_id: str = "default"
    scope_key: str = "default"
    created_by: str | None = None
    org_id: str | None = None
    raw_text: str
    metadata: DocumentMetadata
    chunks: list[DocumentChunk]


class DocumentSummary(BaseModel):
    """Lightweight document summary returned in list responses."""

    id: str
    corpus_id: str
    scope_key: str = "default"
    created_by: str | None = None
    org_id: str | None = None
    chunk_count: int
    metadata: DocumentMetadata


class IngestDocumentResponse(BaseModel):
    """Response payload returned after ingesting a document."""

    id: str
    corpus_id: str
    scope_key: str = "default"
    created_by: str | None = None
    org_id: str | None = None
    chunk_count: int
    metadata: DocumentMetadata
    chunks: list[DocumentChunk]


class DocumentDetailResponse(BaseModel):
    """Full document payload including raw normalized text and chunks."""

    id: str
    corpus_id: str
    scope_key: str = "default"
    created_by: str | None = None
    org_id: str | None = None
    raw_text: str
    chunk_count: int
    metadata: DocumentMetadata
    chunks: list[DocumentChunk]
