"""In-memory thread-safe repositories for user/org-scoped documents, corpora, and eval runs."""

from threading import RLock
from uuid import uuid4

from app.models.corpus import CorpusRecord, CorpusSummary
from app.models.document import DocumentChunk, DocumentRecord, DocumentSummary
from app.models.eval_run import EvalRunRecord, EvalRunStatus


class CorpusConflictError(Exception):
    """Raised when creating a corpus that already exists in the same tenant scope."""


class CorpusNotEmptyError(Exception):
    """Raised when deleting a corpus that still contains documents without cascade."""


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

    def get(self, document_id: str, *, scope_key: str | None = None) -> DocumentRecord | None:
        """Retrieve a document record by ID (and optional scope_key), or None if missing."""
        with self._lock:
            doc = self._documents.get(document_id)
            if doc is None:
                return None
            if scope_key is not None and doc.scope_key != scope_key:
                return None
            return doc

    def list_documents(
        self,
        corpus_id: str | None = None,
        *,
        scope_key: str | None = None,
    ) -> list[DocumentSummary]:
        """List stored document summaries, filtered by corpus_id and/or scope_key."""
        with self._lock:
            docs = [
                doc
                for doc in self._documents.values()
                if (corpus_id is None or doc.corpus_id == corpus_id)
                and (scope_key is None or doc.scope_key == scope_key)
            ]
            return [
                DocumentSummary(
                    id=doc.id,
                    corpus_id=doc.corpus_id,
                    scope_key=doc.scope_key,
                    created_by=doc.created_by,
                    org_id=doc.org_id,
                    chunk_count=len(doc.chunks),
                    metadata=doc.metadata,
                )
                for doc in docs
            ]

    def get_chunks(
        self,
        corpus_id: str | None = None,
        *,
        scope_key: str | None = None,
    ) -> list[DocumentChunk]:
        """Return stored chunks filtered by corpus_id and/or scope_key."""
        with self._lock:
            chunks: list[DocumentChunk] = []
            for doc in self._documents.values():
                if (corpus_id is None or doc.corpus_id == corpus_id) and (
                    scope_key is None or doc.scope_key == scope_key
                ):
                    chunks.extend(doc.chunks)
            return chunks

    def delete(self, document_id: str, *, scope_key: str | None = None) -> bool:
        """Delete a document record by ID if within scope, returning True if deleted."""
        with self._lock:
            doc = self._documents.get(document_id)
            if doc is None:
                return False
            if scope_key is not None and doc.scope_key != scope_key:
                return False
            del self._documents[document_id]
            return True

    def delete_corpus_documents(self, corpus_id: str, *, scope_key: str) -> int:
        """Delete all documents belonging to (scope_key, corpus_id), returning count."""
        with self._lock:
            victim_ids = [
                doc_id
                for doc_id, doc in self._documents.items()
                if doc.scope_key == scope_key and doc.corpus_id == corpus_id
            ]
            for doc_id in victim_ids:
                del self._documents[doc_id]
            return len(victim_ids)

    def clear(self) -> None:
        """Remove all stored documents."""
        with self._lock:
            self._documents.clear()


class CorpusStore:
    """Thread-safe in-memory repository for user/org-scoped corpora."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._corpora: dict[tuple[str, str], CorpusRecord] = {}

    def create(
        self,
        *,
        name: str,
        scope_key: str,
        created_by: str,
        org_id: str | None = None,
        corpus_id: str | None = None,
        description: str = "",
    ) -> CorpusRecord:
        """Create a new corpus within scope_key; raise CorpusConflictError if ID exists."""
        resolved_id = corpus_id or f"corp_{uuid4().hex[:10]}"
        key = (scope_key, resolved_id)
        with self._lock:
            if key in self._corpora:
                raise CorpusConflictError(
                    f"Corpus '{resolved_id}' already exists in this workspace."
                )
            record = CorpusRecord(
                id=resolved_id,
                name=name,
                description=description,
                scope_key=scope_key,
                created_by=created_by,
                org_id=org_id,
            )
            self._corpora[key] = record
            return record

    def ensure(
        self,
        *,
        corpus_id: str,
        scope_key: str,
        created_by: str,
        org_id: str | None = None,
    ) -> CorpusRecord:
        """Return an existing scoped corpus or create it on demand (e.g. during ingestion)."""
        key = (scope_key, corpus_id)
        with self._lock:
            existing = self._corpora.get(key)
            if existing is not None:
                return existing
            record = CorpusRecord(
                id=corpus_id,
                name=corpus_id,
                description="",
                scope_key=scope_key,
                created_by=created_by,
                org_id=org_id,
            )
            self._corpora[key] = record
            return record

    def get(self, corpus_id: str, *, scope_key: str) -> CorpusRecord | None:
        """Retrieve a corpus by ID strictly within scope_key."""
        with self._lock:
            return self._corpora.get((scope_key, corpus_id))

    def summarize(
        self,
        corpus: CorpusRecord,
        document_store: DocumentStore,
    ) -> CorpusSummary:
        """Build a CorpusSummary enriched with live document and chunk counts."""
        docs = document_store.list_documents(corpus_id=corpus.id, scope_key=corpus.scope_key)
        return CorpusSummary(
            id=corpus.id,
            name=corpus.name,
            description=corpus.description,
            scope_key=corpus.scope_key,
            created_by=corpus.created_by,
            org_id=corpus.org_id,
            document_count=len(docs),
            chunk_count=sum(doc.chunk_count for doc in docs),
            created_at=corpus.created_at,
        )

    def list_corpora(
        self,
        *,
        scope_key: str,
        document_store: DocumentStore,
    ) -> list[CorpusSummary]:
        """List all corpora belonging to scope_key with live counts."""
        with self._lock:
            records = [
                corpus
                for (entry_scope, _), corpus in self._corpora.items()
                if entry_scope == scope_key
            ]
        return [self.summarize(record, document_store) for record in records]

    def delete(
        self,
        corpus_id: str,
        *,
        scope_key: str,
        document_store: DocumentStore,
        cascade: bool = False,
    ) -> bool:
        """Delete a scoped corpus; refuse if non-empty unless cascade=True."""
        key = (scope_key, corpus_id)
        with self._lock:
            if key not in self._corpora:
                return False
            docs = document_store.list_documents(corpus_id=corpus_id, scope_key=scope_key)
            if docs and not cascade:
                raise CorpusNotEmptyError(
                    f"Corpus '{corpus_id}' contains {len(docs)} document(s). "
                    "Pass cascade=true to delete it with its documents."
                )
            if cascade:
                document_store.delete_corpus_documents(corpus_id, scope_key=scope_key)
            del self._corpora[key]
            return True

    def clear(self) -> None:
        """Remove all stored corpora."""
        with self._lock:
            self._corpora.clear()


class EvalRunStore:
    """Thread-safe in-memory repository for user/org-scoped evaluation runs."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._runs: dict[str, EvalRunRecord] = {}

    def create(
        self,
        *,
        name: str,
        corpus_id: str,
        model: str,
        scope_key: str,
        created_by: str,
        org_id: str | None = None,
        dataset_id: str | None = None,
    ) -> EvalRunRecord:
        """Create and store a new scoped EvalRunRecord."""
        run = EvalRunRecord(
            id=f"eval_{uuid4().hex[:12]}",
            name=name,
            corpus_id=corpus_id,
            dataset_id=dataset_id,
            model=model,
            status=EvalRunStatus.QUEUED,
            scope_key=scope_key,
            created_by=created_by,
            org_id=org_id,
        )
        with self._lock:
            self._runs[run.id] = run
            return run

    def get(self, run_id: str, *, scope_key: str | None = None) -> EvalRunRecord | None:
        """Fetch an eval run by ID, optionally enforcing scope_key isolation."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            if scope_key is not None and run.scope_key != scope_key:
                return None
            return run

    def list_runs(
        self,
        *,
        scope_key: str | None = None,
        corpus_id: str | None = None,
    ) -> list[EvalRunRecord]:
        """List eval runs filtered by scope_key and optional corpus_id."""
        with self._lock:
            return [
                run
                for run in self._runs.values()
                if (scope_key is None or run.scope_key == scope_key)
                and (corpus_id is None or run.corpus_id == corpus_id)
            ]

    def update_status(
        self,
        run_id: str,
        *,
        status: EvalRunStatus,
        scope_key: str | None = None,
        metrics: dict[str, float] | None = None,
    ) -> EvalRunRecord | None:
        """Update run status and optional metrics if the run exists within scope."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            if scope_key is not None and run.scope_key != scope_key:
                return None
            updated = run.model_copy(
                update={
                    "status": status,
                    "metrics": dict(metrics) if metrics is not None else run.metrics,
                }
            )
            self._runs[run_id] = updated
            return updated

    def delete(self, run_id: str, *, scope_key: str | None = None) -> bool:
        """Delete an eval run by ID if within scope, returning True if deleted."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return False
            if scope_key is not None and run.scope_key != scope_key:
                return False
            del self._runs[run_id]
            return True

    def clear(self) -> None:
        """Remove all stored eval runs."""
        with self._lock:
            self._runs.clear()
