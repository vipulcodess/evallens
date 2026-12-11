"""User/organization-scoped corpus management API endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from app.models.auth import AuthContext
from app.models.corpus import CorpusCreateRequest, CorpusSummary
from app.routers.documents import get_corpus_store, get_document_store
from app.services.auth import require_auth
from app.services.store import (
    CorpusConflictError,
    CorpusNotEmptyError,
    CorpusStore,
    DocumentStore,
)

router = APIRouter(prefix="/api/corpora", tags=["corpora"])


@router.post("", response_model=CorpusSummary, status_code=status.HTTP_201_CREATED)
def create_corpus(
    payload: CorpusCreateRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    corpus_store: Annotated[CorpusStore, Depends(get_corpus_store)],
    document_store: Annotated[DocumentStore, Depends(get_document_store)],
) -> CorpusSummary:
    """Create a new corpus scoped to the authenticated user or active organization."""
    try:
        record = corpus_store.create(
            name=payload.name,
            description=payload.description,
            corpus_id=payload.id,
            scope_key=auth.scope_key,
            created_by=auth.user_id,
            org_id=auth.org_id,
        )
    except CorpusConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return corpus_store.summarize(record, document_store)


@router.get("", response_model=list[CorpusSummary])
def list_corpora(
    auth: Annotated[AuthContext, Depends(require_auth)],
    corpus_store: Annotated[CorpusStore, Depends(get_corpus_store)],
    document_store: Annotated[DocumentStore, Depends(get_document_store)],
) -> list[CorpusSummary]:
    """List corpora belonging to the authenticated user or active organization."""
    return corpus_store.list_corpora(scope_key=auth.scope_key, document_store=document_store)


@router.get("/{corpus_id}", response_model=CorpusSummary)
def get_corpus(
    corpus_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    corpus_store: Annotated[CorpusStore, Depends(get_corpus_store)],
    document_store: Annotated[DocumentStore, Depends(get_document_store)],
) -> CorpusSummary:
    """Fetch a single corpus within the active user/org scope."""
    record = corpus_store.get(corpus_id, scope_key=auth.scope_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Corpus '{corpus_id}' not found.",
        )
    return corpus_store.summarize(record, document_store)


@router.delete("/{corpus_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_corpus(
    corpus_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    corpus_store: Annotated[CorpusStore, Depends(get_corpus_store)],
    document_store: Annotated[DocumentStore, Depends(get_document_store)],
    cascade: Annotated[bool, Query()] = False,
) -> Response:
    """Delete a scoped corpus, optionally cascading deletion to its documents."""
    try:
        deleted = corpus_store.delete(
            corpus_id,
            scope_key=auth.scope_key,
            document_store=document_store,
            cascade=cascade,
        )
    except CorpusNotEmptyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Corpus '{corpus_id}' not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
