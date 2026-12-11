"""User/organization-scoped evaluation run API endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from app.models.auth import AuthContext
from app.models.eval_run import EvalRunCreateRequest, EvalRunRecord
from app.services.auth import require_auth
from app.services.store import EvalRunStore

router = APIRouter(prefix="/api/eval-runs", tags=["eval-runs"])


def get_eval_run_store(request: Request) -> EvalRunStore:
    """Resolve the application-scoped EvalRunStore from FastAPI app state."""
    store = getattr(request.app.state, "eval_run_store", None)
    if not isinstance(store, EvalRunStore):
        store = EvalRunStore()
        request.app.state.eval_run_store = store
    return store


@router.post("", response_model=EvalRunRecord, status_code=status.HTTP_201_CREATED)
def create_eval_run(
    payload: EvalRunCreateRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
) -> EvalRunRecord:
    """Register a new evaluation run scoped to the active Clerk user or organization."""
    return store.create(
        name=payload.name,
        corpus_id=payload.corpus_id,
        dataset_id=payload.dataset_id,
        model=payload.model,
        scope_key=auth.scope_key,
        created_by=auth.user_id,
        org_id=auth.org_id,
    )


@router.get("", response_model=list[EvalRunRecord])
def list_eval_runs(
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
    corpus_id: Annotated[str | None, Query()] = None,
) -> list[EvalRunRecord]:
    """List evaluation runs within the active user/org scope."""
    return store.list_runs(scope_key=auth.scope_key, corpus_id=corpus_id)


@router.get("/{run_id}", response_model=EvalRunRecord)
def get_eval_run(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
) -> EvalRunRecord:
    """Fetch a single evaluation run within the active user/org scope."""
    record = store.get(run_id, scope_key=auth.scope_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )
    return record


@router.delete("/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_eval_run(
    run_id: str,
    auth: Annotated[AuthContext, Depends(require_auth)],
    store: Annotated[EvalRunStore, Depends(get_eval_run_store)],
) -> Response:
    """Delete an evaluation run within the active user/org scope."""
    if not store.delete(run_id, scope_key=auth.scope_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Eval run '{run_id}' not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
