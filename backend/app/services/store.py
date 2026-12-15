"""In-memory thread-safe repositories for user/org-scoped documents, corpora, and eval runs."""

from datetime import UTC, datetime
from threading import RLock
from uuid import uuid4

from app.models.corpus import CorpusRecord, CorpusSummary
from app.models.document import DocumentChunk, DocumentRecord, DocumentSummary
from app.models.eval_dataset import (
    EvalDatasetRecord,
    EvalDatasetSummary,
    GoldenEvalCase,
    GoldenEvalCaseInput,
)
from app.models.eval_run import (
    EvalCaseResult,
    EvalCaseStatus,
    EvalRunConfig,
    EvalRunRecord,
    EvalRunStatus,
)


class CorpusConflictError(Exception):
    """Raised when creating a corpus that already exists in the same tenant scope."""


class CorpusNotEmptyError(Exception):
    """Raised when deleting a corpus that still contains documents without cascade."""


class EvalDatasetConflictError(Exception):
    """Raised when creating an eval dataset whose ID already exists in the same scope."""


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
        config: EvalRunConfig | None = None,
        total_cases: int = 0,
        provider: str | None = None,
    ) -> EvalRunRecord:
        """Create and store a new scoped EvalRunRecord."""
        run = EvalRunRecord(
            id=f"eval_{uuid4().hex[:12]}",
            name=name,
            corpus_id=corpus_id,
            dataset_id=dataset_id,
            model=model,
            provider=provider,
            status=EvalRunStatus.QUEUED,
            scope_key=scope_key,
            created_by=created_by,
            org_id=org_id,
            config=config or EvalRunConfig(),
            total_cases=total_cases,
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
        dataset_id: str | None = None,
        status: EvalRunStatus | None = None,
    ) -> list[EvalRunRecord]:
        """List eval runs filtered by scope_key and optional corpus/dataset/status."""
        with self._lock:
            return [
                run
                for run in self._runs.values()
                if (scope_key is None or run.scope_key == scope_key)
                and (corpus_id is None or run.corpus_id == corpus_id)
                and (dataset_id is None or run.dataset_id == dataset_id)
                and (status is None or run.status == status)
            ]

    def mark_running(
        self,
        run_id: str,
        *,
        total_cases: int,
        scope_key: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        config: EvalRunConfig | None = None,
    ) -> EvalRunRecord | None:
        """Transition an eval run into RUNNING state and reset execution counters."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            if scope_key is not None and run.scope_key != scope_key:
                return None
            updated = run.model_copy(
                update={
                    "status": EvalRunStatus.RUNNING,
                    "provider": provider if provider is not None else run.provider,
                    "model": model if model is not None else run.model,
                    "config": config if config is not None else run.config,
                    "total_cases": total_cases,
                    "completed_cases": 0,
                    "failed_cases": 0,
                    "error": None,
                    "metrics": {},
                    "case_results": [],
                    "started_at": datetime.now(UTC),
                    "completed_at": None,
                }
            )
            self._runs[run_id] = updated
            return updated

    def record_case_result(self, run_id: str, result: EvalCaseResult) -> EvalRunRecord | None:
        """Append a finished case result and increment live run progress counters."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            next_results = [*run.case_results, result]
            is_failed = result.status == EvalCaseStatus.FAILED
            updated = run.model_copy(
                update={
                    "case_results": next_results,
                    "completed_cases": run.completed_cases + (0 if is_failed else 1),
                    "failed_cases": run.failed_cases + (1 if is_failed else 0),
                }
            )
            self._runs[run_id] = updated
            return updated

    def finalize_run(
        self,
        run_id: str,
        *,
        status: EvalRunStatus,
        metrics: dict[str, float],
        case_results: list[EvalCaseResult] | None = None,
        error: str | None = None,
    ) -> EvalRunRecord | None:
        """Finalize an eval run with terminal status, ordered results, and aggregate metrics."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            final_results = case_results if case_results is not None else run.case_results
            completed_count = sum(
                1 for item in final_results if item.status == EvalCaseStatus.COMPLETED
            )
            failed_count = sum(1 for item in final_results if item.status == EvalCaseStatus.FAILED)
            updated = run.model_copy(
                update={
                    "status": status,
                    "metrics": dict(metrics),
                    "case_results": final_results,
                    "completed_cases": completed_count,
                    "failed_cases": failed_count,
                    "error": error,
                    "completed_at": datetime.now(UTC),
                }
            )
            self._runs[run_id] = updated
            return updated

    def update_scores(
        self,
        run_id: str,
        *,
        scope_key: str,
        case_results: list[EvalCaseResult],
        metrics: dict[str, float],
    ) -> EvalRunRecord | None:
        """Update per-case scores/judge details and aggregate metrics on an existing run."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.scope_key != scope_key:
                return None
            updated = run.model_copy(
                update={
                    "case_results": case_results,
                    "metrics": dict(metrics),
                }
            )
            self._runs[run_id] = updated
            return updated

    def update_status(
        self,
        run_id: str,
        *,
        status: EvalRunStatus,
        scope_key: str | None = None,
        metrics: dict[str, float] | None = None,
        error: str | None = None,
    ) -> EvalRunRecord | None:
        """Update run status and optional metrics if the run exists within scope."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            if scope_key is not None and run.scope_key != scope_key:
                return None
            terminal = status in {
                EvalRunStatus.COMPLETED,
                EvalRunStatus.FAILED,
                EvalRunStatus.CANCELLED,
            }
            updated = run.model_copy(
                update={
                    "status": status,
                    "metrics": dict(metrics) if metrics is not None else run.metrics,
                    "error": error if error is not None else run.error,
                    "completed_at": datetime.now(UTC) if terminal else run.completed_at,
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


def _materialize_cases(cases: list[GoldenEvalCaseInput]) -> list[GoldenEvalCase]:
    """Assign deterministic fallback IDs to any case inputs missing an explicit id."""
    seen_ids: set[str] = {case.id for case in cases if case.id is not None}
    materialized: list[GoldenEvalCase] = []
    for case in cases:
        case_id = case.id
        if case_id is None:
            while True:
                candidate = f"case_{uuid4().hex[:10]}"
                if candidate not in seen_ids:
                    case_id = candidate
                    seen_ids.add(candidate)
                    break
        materialized.append(
            GoldenEvalCase(
                id=case_id,
                question=case.question,
                expected_answer=case.expected_answer,
                expected_source_chunk_ids=list(case.expected_source_chunk_ids),
                tags=list(case.tags),
                notes=case.notes,
            )
        )
    return materialized


class EvalDatasetStore:
    """Thread-safe in-memory repository for user/org-scoped golden evaluation datasets."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._datasets: dict[tuple[str, str], EvalDatasetRecord] = {}

    def create(
        self,
        *,
        name: str,
        corpus_id: str,
        cases: list[GoldenEvalCaseInput],
        scope_key: str,
        created_by: str,
        org_id: str | None = None,
        dataset_id: str | None = None,
        description: str = "",
    ) -> EvalDatasetRecord:
        """Create and store a scoped EvalDatasetRecord; raise on duplicate explicit ID."""
        resolved_id = dataset_id or f"ds_{uuid4().hex[:10]}"
        key = (scope_key, resolved_id)
        materialized_cases = _materialize_cases(cases)
        now = datetime.now(UTC)

        with self._lock:
            if key in self._datasets:
                raise EvalDatasetConflictError(
                    f"Eval dataset '{resolved_id}' already exists in this workspace."
                )
            record = EvalDatasetRecord(
                id=resolved_id,
                name=name,
                description=description,
                corpus_id=corpus_id,
                cases=materialized_cases,
                case_count=len(materialized_cases),
                scope_key=scope_key,
                created_by=created_by,
                org_id=org_id,
                created_at=now,
                updated_at=now,
            )
            self._datasets[key] = record
            return record

    def get(self, dataset_id: str, *, scope_key: str) -> EvalDatasetRecord | None:
        """Fetch a golden eval dataset by ID strictly within scope_key."""
        with self._lock:
            return self._datasets.get((scope_key, dataset_id))

    def list_datasets(
        self,
        *,
        scope_key: str,
        corpus_id: str | None = None,
    ) -> list[EvalDatasetSummary]:
        """List golden eval dataset summaries within scope_key, optionally filtered by corpus."""
        with self._lock:
            records = [
                ds
                for (entry_scope, _), ds in self._datasets.items()
                if entry_scope == scope_key and (corpus_id is None or ds.corpus_id == corpus_id)
            ]
        return [
            EvalDatasetSummary(
                id=ds.id,
                name=ds.name,
                description=ds.description,
                corpus_id=ds.corpus_id,
                case_count=ds.case_count,
                scope_key=ds.scope_key,
                created_by=ds.created_by,
                org_id=ds.org_id,
                created_at=ds.created_at,
                updated_at=ds.updated_at,
            )
            for ds in records
        ]

    def update(
        self,
        dataset_id: str,
        *,
        scope_key: str,
        name: str | None = None,
        description: str | None = None,
        corpus_id: str | None = None,
        cases: list[GoldenEvalCaseInput] | None = None,
    ) -> EvalDatasetRecord | None:
        """Update metadata or cases for a dataset in scope_key, returning None if missing."""
        key = (scope_key, dataset_id)
        with self._lock:
            existing = self._datasets.get(key)
            if existing is None:
                return None

            next_cases = _materialize_cases(cases) if cases is not None else existing.cases
            updated = existing.model_copy(
                update={
                    "name": name if name is not None else existing.name,
                    "description": description if description is not None else existing.description,
                    "corpus_id": corpus_id if corpus_id is not None else existing.corpus_id,
                    "cases": next_cases,
                    "case_count": len(next_cases),
                    "updated_at": datetime.now(UTC),
                }
            )
            self._datasets[key] = updated
            return updated

    def delete(self, dataset_id: str, *, scope_key: str) -> bool:
        """Delete a dataset by ID within scope_key, returning True if deleted."""
        key = (scope_key, dataset_id)
        with self._lock:
            if key not in self._datasets:
                return False
            del self._datasets[key]
            return True

    def clear(self) -> None:
        """Remove all stored eval datasets."""
        with self._lock:
            self._datasets.clear()
