"""Document ingestion orchestrator combining parsing, metadata, chunking, and storage."""

import hashlib
import re
from pathlib import Path
from uuid import uuid4

from app.models.document import DocumentMetadata, DocumentRecord
from app.services.chunking import ChunkingConfig, chunk_document
from app.services.parsers import parse_document
from app.services.store import CorpusStore, DocumentStore

_WORD_RE = re.compile(r"\S+")


class IngestionService:
    """Service that ingests PDF, Markdown, and TXT documents into semantic chunks."""

    def __init__(
        self,
        store: DocumentStore,
        corpus_store: CorpusStore | None = None,
    ) -> None:
        self._store = store
        self._corpus_store = corpus_store

    def ingest_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        content_type: str | None = None,
        corpus_id: str = "default",
        chunk_config: ChunkingConfig | None = None,
        *,
        scope_key: str = "default",
        created_by: str | None = None,
        org_id: str | None = None,
    ) -> DocumentRecord:
        """Parse, extract metadata, chunk, and persist an uploaded document."""
        clean_filename = Path(filename).name or "untitled"
        parsed = parse_document(
            raw_bytes=raw_bytes,
            filename=clean_filename,
            content_type=content_type,
        )

        document_id = f"doc_{uuid4().hex[:12]}"
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        word_count = len(_WORD_RE.findall(parsed.text))
        char_count = len(parsed.text)

        chunks = chunk_document(
            document_id=document_id,
            filename=clean_filename,
            parsed=parsed,
            config=chunk_config,
        )

        metadata = DocumentMetadata(
            filename=clean_filename,
            format=parsed.format,
            size_bytes=len(raw_bytes),
            content_hash=content_hash,
            title=parsed.title,
            author=parsed.author,
            page_count=parsed.page_count,
            word_count=word_count,
            char_count=char_count,
            headings=parsed.headings,
            frontmatter=parsed.frontmatter,
        )

        resolved_corpus_id = corpus_id.strip() or "default"
        if self._corpus_store is not None:
            self._corpus_store.ensure(
                corpus_id=resolved_corpus_id,
                scope_key=scope_key,
                created_by=created_by or scope_key,
                org_id=org_id,
            )

        record = DocumentRecord(
            id=document_id,
            corpus_id=resolved_corpus_id,
            scope_key=scope_key,
            created_by=created_by,
            org_id=org_id,
            raw_text=parsed.text,
            metadata=metadata,
            chunks=chunks,
        )
        return self._store.save(record)
