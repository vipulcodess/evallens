"""User/organization-scoped document ingestion and management API endpoints."""

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)

from app.config import Settings, get_settings
from app.models.auth import AuthContext
from app.models.document import (
    DocumentDetailResponse,
    DocumentSummary,
    IngestDocumentResponse,
)
from app.services.auth import require_auth
from app.services.chunking import ChunkingConfig
from app.services.ingestion import IngestionService
from app.services.parsers import DocumentParseError, UnsupportedFormatError
from app.services.store import CorpusStore, DocumentStore

router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_document_store(request: Request) -> DocumentStore:
    """Resolve the application-scoped DocumentStore from FastAPI app state."""
    store = getattr(request.app.state, "document_store", None)
    if not isinstance(store, DocumentStore):
        store = DocumentStore()
        request.app.state.document_store = store
    return store


def get_corpus_store(request: Request) -> CorpusStore:
    """Resolve the application-scoped CorpusStore from FastAPI app state."""
    store = getattr(request.app.state, "corpus_store", None)
    if not isinstance(store, CorpusStore):
        store = CorpusStore()
        request.app.state.corpus_store = store
    return store


def get_ingestion_service(
    store: Annotated[DocumentStore, Depends(get_document_store)],
    corpus_store: Annotated[CorpusStore, Depends(get_corpus_store)],
) -> IngestionService:
    """Build an IngestionService backed by the active DocumentStore and CorpusStore."""
    return IngestionService(store=store, corpus_store=corpus_store)


@router.post(
    "/ingest",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(
    file: Annotated[UploadFile, File(...)],
    auth: Annotated[AuthContext, Depends(require_auth)],
    settings: Annotated[Settings, Depends(get_settings)],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    corpus_id: Annotated[str, Form()] = "default",
    chunk_size: Annotated[int | None, Form()] = None,
    chunk_overlap: Annotated[int | None, Form()] = None,
) -> IngestDocumentResponse:
    """Ingest a PDF, Markdown, or TXT file into user/org-scoped semantic chunks."""
    resolved_size = chunk_size if chunk_size is not None else settings.default_chunk_size
    resolved_overlap = (
        chunk_overlap if chunk_overlap is not None else settings.default_chunk_overlap
    )

    try:
        chunk_config = ChunkingConfig(chunk_size=resolved_size, chunk_overlap=resolved_overlap)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    raw_bytes = await file.read()
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_bytes} bytes.",
        )

    filename = file.filename or "untitled"
    try:
        record = service.ingest_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            content_type=file.content_type,
            corpus_id=corpus_id,
            chunk_config=chunk_config,
            scope_key=auth.scope_key,
            created_by=auth.user_id,
            org_id=auth.org_id,
        )
    except UnsupportedFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except DocumentParseError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return IngestDocumentResponse(
        id=record.id,
        corpus_id=record.corpus_id,
        scope_key=record.scope_key,
        created_by=record.created_by,
        org_id=record.org_id,
        chunk_count=len(record.chunks),
        metadata=record.metadata,
        chunks=record.chunks,
    )


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[DocumentStore, Depends(get_document_store)],
    corpus_id: Annotated[str | None, Query()] = None,
) -> list[DocumentSummary]:
    """List ingested document summaries within the active user/org scope."""
    return store.list_documents(corpus_id=corpus_id, scope_key=auth.scope_key)


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[DocumentStore, Depends(get_document_store)],
) -> DocumentDetailResponse:
    """Fetch a single ingested document within the active user/org scope."""
    record = store.get(document_id, scope_key=auth.scope_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return DocumentDetailResponse(
        id=record.id,
        corpus_id=record.corpus_id,
        scope_key=record.scope_key,
        created_by=record.created_by,
        org_id=record.org_id,
        raw_text=record.raw_text,
        chunk_count=len(record.chunks),
        metadata=record.metadata,
        chunks=record.chunks,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[DocumentStore, Depends(get_document_store)],
) -> Response:
    """Delete an ingested document within the active user/org scope."""
    if not store.delete(document_id, scope_key=auth.scope_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
