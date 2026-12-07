"""In-memory document and chunk repository with corpus filtering."""

from threading import RLock

from app.models.document import DocumentChunk, DocumentRecord, DocumentSummary


class DocumentStore:
    """Thread-safe in-memory repository for ingested documents and chunks."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._documents: dict[str, DocumentRecord] = {}

    def save(self, document: DocumentRecord) -> DocumentRecord:
        """Store or replace a document record."""
        with self._lock:
            self._documents[document.id] = document
            return document

    def get(self, document_id: str) -> DocumentRecord | None:
        """Retrieve a document record by ID, or None if missing."""
        with self._lock:
            return self._documents.get(document_id)

    def list_documents(self, corpus_id: str | None = None) -> list[DocumentSummary]:
        """List stored document summaries, optionally filtered by corpus_id."""
        with self._lock:
            docs = [
                doc
                for doc in self._documents.values()
                if corpus_id is None or doc.corpus_id == corpus_id
            ]
            return [
                DocumentSummary(
                    id=doc.id,
                    corpus_id=doc.corpus_id,
                    chunk_count=len(doc.chunks),
                    metadata=doc.metadata,
                )
                for doc in docs
            ]

    def get_chunks(self, corpus_id: str | None = None) -> list[DocumentChunk]:
        """Return all stored chunks, optionally filtered by corpus_id."""
        with self._lock:
            chunks: list[DocumentChunk] = []
            for doc in self._documents.values():
                if corpus_id is None or doc.corpus_id == corpus_id:
                    chunks.extend(doc.chunks)
            return chunks

    def delete(self, document_id: str) -> bool:
        """Delete a document record by ID, returning True if it existed."""
        with self._lock:
            return self._documents.pop(document_id, None) is not None

    def clear(self) -> None:
        """Remove all stored documents."""
        with self._lock:
            self._documents.clear()
