"""Hybrid search API endpoint combining dense vectors, BM25, and RRF."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.config import Settings, get_settings
from app.models.auth import AuthContext
from app.models.search import HybridSearchRequest, HybridSearchResponse
from app.routers.documents import get_document_store
from app.services.auth import require_auth
from app.services.embeddings import EmbeddingError, build_embedding_provider
from app.services.hybrid_search import HybridSearchService
from app.services.reranker import RerankError, build_reranker_provider
from app.services.store import DocumentStore

router = APIRouter(prefix="/api/search", tags=["search"])


def get_hybrid_search_service(
    request: Request,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HybridSearchService:
    """Resolve or lazily initialize the application-scoped HybridSearchService."""
    service = getattr(request.app.state, "hybrid_search_service", None)
    if not isinstance(service, HybridSearchService):
        embedder = build_embedding_provider(settings)
        reranker = build_reranker_provider(settings)
        service = HybridSearchService(
            store=store,
            embedder=embedder,
            reranker=reranker,
            default_rrf_k=settings.rrf_k,
        )
        request.app.state.hybrid_search_service = service
    return service


@router.post("", response_model=HybridSearchResponse)
async def hybrid_search(
    payload: HybridSearchRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    service: Annotated[HybridSearchService, Depends(get_hybrid_search_service)],
) -> HybridSearchResponse:
    """Search user/org-scoped document chunks using hybrid dense + BM25 retrieval and RRF."""
    try:
        return await service.search(
            payload.query,
            scope_key=auth.scope_key,
            corpus_id=payload.corpus_id,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            rrf_k=payload.rrf_k,
            dense_weight=payload.dense_weight,
            bm25_weight=payload.bm25_weight,
            rerank=payload.rerank,
            rerank_top_n=payload.rerank_top_n,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, RerankError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
