"""User/organization-scoped golden evaluation dataset API endpoints."""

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
from app.models.eval_dataset import (
    EvalDatasetCreateRequest,
    EvalDatasetRecord,
    EvalDatasetSummary,
    EvalDatasetUpdateRequest,
)
from app.services.auth import require_auth
from app.services.eval_datasets import (
    EvalDatasetParseError,
    UnsupportedDatasetFormatError,
    parse_eval_dataset_bytes,
)
from app.services.store import EvalDatasetConflictError, EvalDatasetStore

router = APIRouter(prefix="/api/eval-datasets", tags=["eval-datasets"])


def get_eval_dataset_store(request: Request) -> EvalDatasetStore:
    """Resolve the application-scoped EvalDatasetStore from FastAPI app state."""
    store = getattr(request.app.state, "eval_dataset_store", None)
    if not isinstance(store, EvalDatasetStore):
        store = EvalDatasetStore()
        request.app.state.eval_dataset_store = store
    return store


@router.post("", response_model=EvalDatasetRecord, status_code=status.HTTP_201_CREATED)
def create_eval_dataset(
    payload: EvalDatasetCreateRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalDatasetStore, Depends(get_eval_dataset_store)],
) -> EvalDatasetRecord:
    """Create a golden evaluation dataset scoped to the active Clerk user or organization."""
    try:
        return store.create(
            name=payload.name,
            description=payload.description,
            corpus_id=payload.corpus_id,
            cases=payload.cases,
            dataset_id=payload.id,
            scope_key=auth.scope_key,
            created_by=auth.user_id,
            org_id=auth.org_id,
        )
    except EvalDatasetConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post("/import", response_model=EvalDatasetRecord, status_code=status.HTTP_201_CREATED)
async def import_eval_dataset(
    file: Annotated[UploadFile, File(...)],
    auth: Annotated[AuthContext, Depends(require_auth)],
    settings: Annotated[Settings, Depends(get_settings)],
    store: Annotated[EvalDatasetStore, Depends(get_eval_dataset_store)],
    name: Annotated[str | None, Form()] = None,
    description: Annotated[str | None, Form()] = None,
    corpus_id: Annotated[str | None, Form()] = None,
) -> EvalDatasetRecord:
    """Import a golden evaluation dataset from a JSON, JSONL, or CSV file."""
    raw_bytes = await file.read()
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_bytes} bytes.",
        )

    filename = file.filename or "dataset.json"
    try:
        parsed = parse_eval_dataset_bytes(
            raw_bytes,
            filename=filename,
            name_override=name,
            description_override=description,
            corpus_id_override=corpus_id,
        )
    except UnsupportedDatasetFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except EvalDatasetParseError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    try:
        return store.create(
            name=parsed.name,
            description=parsed.description,
            corpus_id=parsed.corpus_id,
            cases=parsed.cases,
            dataset_id=parsed.id,
            scope_key=auth.scope_key,
            created_by=auth.user_id,
            org_id=auth.org_id,
        )
    except EvalDatasetConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get("", response_model=list[EvalDatasetSummary])
def list_eval_datasets(
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalDatasetStore, Depends(get_eval_dataset_store)],
    corpus_id: Annotated[str | None, Query()] = None,
) -> list[EvalDatasetSummary]:
    """List golden evaluation datasets within the active user/org scope."""
    return store.list_datasets(scope_key=auth.scope_key, corpus_id=corpus_id)


@router.get("/{dataset_id}", response_model=EvalDatasetRecord)
def get_eval_dataset(
    dataset_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalDatasetStore, Depends(get_eval_dataset_store)],
) -> EvalDatasetRecord:
    """Fetch a single golden evaluation dataset within the active user/org scope."""
    record = store.get(dataset_id, scope_key=auth.scope_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval dataset '{dataset_id}' not found.",
        )
    return record


@router.put("/{dataset_id}", response_model=EvalDatasetRecord)
def update_eval_dataset(
    dataset_id: str,
    payload: EvalDatasetUpdateRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalDatasetStore, Depends(get_eval_dataset_store)],
) -> EvalDatasetRecord:
    """Update metadata or cases for a golden evaluation dataset within scope."""
    updated = store.update(
        dataset_id,
        scope_key=auth.scope_key,
        name=payload.name,
        description=payload.description,
        corpus_id=payload.corpus_id,
        cases=payload.cases,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval dataset '{dataset_id}' not found.",
        )
    return updated


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_eval_dataset(
    dataset_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalDatasetStore, Depends(get_eval_dataset_store)],
) -> Response:
    """Delete a golden evaluation dataset within the active user/org scope."""
    if not store.delete(dataset_id, scope_key=auth.scope_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval dataset '{dataset_id}' not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
