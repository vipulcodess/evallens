"""FastAPI application entrypoint and factory."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers.documents import router as documents_router
from app.routers.health import router as health_router
from app.routers.search import router as search_router
from app.services.embeddings import build_embedding_provider
from app.services.hybrid_search import HybridSearchService
from app.services.reranker import build_reranker_provider
from app.services.store import DocumentStore


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    store = DocumentStore()
    embedder = build_embedding_provider(settings)
    reranker = build_reranker_provider(settings)
    app.state.document_store = store
    app.state.embedding_provider = embedder
    app.state.reranker_provider = reranker
    app.state.hybrid_search_service = HybridSearchService(
        store=store,
        embedder=embedder,
        reranker=reranker,
        default_rrf_k=settings.rrf_k,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(search_router)
    return app


app = create_app()
