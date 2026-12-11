"""Citation-grounded SSE /api/query endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.models.auth import AuthContext
from app.models.query import QueryRequest
from app.routers.search import get_hybrid_search_service
from app.services.auth import require_auth
from app.services.embeddings import EmbeddingError
from app.services.hybrid_search import HybridSearchService
from app.services.llm import build_llm_provider
from app.services.query import QueryService
from app.services.reranker import RerankError

router = APIRouter(prefix="/api/query", tags=["query"])


def get_query_service(
    request: Request,
    search_service: Annotated[HybridSearchService, Depends(get_hybrid_search_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> QueryService:
    """Resolve or lazily initialize the application-scoped QueryService."""
    service = getattr(request.app.state, "query_service", None)
    if not isinstance(service, QueryService):
        llm_provider = getattr(request.app.state, "llm_provider", None)
        if llm_provider is None:
            llm_provider = build_llm_provider(settings)
            request.app.state.llm_provider = llm_provider
        service = QueryService(
            search_service=search_service,
            llm_provider=llm_provider,
            default_temperature=settings.llm_temperature,
            default_max_tokens=settings.llm_max_tokens,
        )
        request.app.state.query_service = service
    return service


@router.post("")
async def query_with_citations(
    payload: QueryRequest,
    auth: Annotated[AuthContext, Depends(require_auth)],
    service: Annotated[QueryService, Depends(get_query_service)],
) -> StreamingResponse:
    """Stream a citation-grounded answer over SSE scoped to the active user/org."""
    try:
        search_response, sources = await service.retrieve_sources(
            payload,
            scope_key=auth.scope_key,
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

    return StreamingResponse(
        service.stream_sse(payload, search_response, sources),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
