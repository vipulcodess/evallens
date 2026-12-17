"""FastAPI application entrypoint and factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.routers.auth import router as auth_router
from app.routers.corpora import router as corpora_router
from app.routers.documents import router as documents_router
from app.routers.eval_datasets import router as eval_datasets_router
from app.routers.eval_runs import router as eval_runs_router
from app.routers.health import router as health_router
from app.routers.query import router as query_router
from app.routers.search import router as search_router
from app.services.auth import build_clerk_verifier
from app.services.embeddings import build_embedding_provider
from app.services.eval_judge import build_eval_judge
from app.services.eval_runner import EvalRunnerService
from app.services.hybrid_search import HybridSearchService
from app.services.llm import build_llm_provider
from app.services.query import QueryService
from app.services.reranker import build_reranker_provider
from app.services.store import CorpusStore, DocumentStore, EvalDatasetStore, EvalRunStore


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Cancel any active background eval runner tasks and close DB connections on shutdown."""
    try:
        yield
    finally:
        runner = getattr(app.state, "eval_runner_service", None)
        if isinstance(runner, EvalRunnerService):
            await runner.shutdown()
        run_store = getattr(app.state, "eval_run_store", None)
        if isinstance(run_store, EvalRunStore):
            run_store.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=_lifespan,
    )
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: resolved_settings
    store = DocumentStore()
    corpus_store = CorpusStore()
    eval_dataset_store = EvalDatasetStore()
    eval_run_store = EvalRunStore(db_path=resolved_settings.eval_db_path)
    clerk_verifier = build_clerk_verifier(resolved_settings)
    embedder = build_embedding_provider(resolved_settings)
    reranker = build_reranker_provider(resolved_settings)
    search_service = HybridSearchService(
        store=store,
        embedder=embedder,
        reranker=reranker,
        default_rrf_k=resolved_settings.rrf_k,
    )
    llm_provider = build_llm_provider(resolved_settings)
    eval_judge = build_eval_judge(resolved_settings)
    query_service = QueryService(
        search_service=search_service,
        llm_provider=llm_provider,
        default_temperature=resolved_settings.llm_temperature,
        default_max_tokens=resolved_settings.llm_max_tokens,
    )
    eval_runner_service = EvalRunnerService(
        run_store=eval_run_store,
        dataset_store=eval_dataset_store,
        search_service=search_service,
        llm_provider=llm_provider,
        eval_judge=eval_judge,
        default_temperature=resolved_settings.llm_temperature,
        default_max_tokens=resolved_settings.llm_max_tokens,
        default_max_concurrency=resolved_settings.eval_max_concurrency,
    )
    app.state.document_store = store
    app.state.corpus_store = corpus_store
    app.state.eval_dataset_store = eval_dataset_store
    app.state.eval_run_store = eval_run_store
    app.state.clerk_verifier = clerk_verifier
    app.state.embedding_provider = embedder
    app.state.reranker_provider = reranker
    app.state.hybrid_search_service = search_service
    app.state.llm_provider = llm_provider
    app.state.eval_judge = eval_judge
    app.state.query_service = query_service
    app.state.eval_runner_service = eval_runner_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(corpora_router)
    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(query_router)
    app.include_router(eval_datasets_router)
    app.include_router(eval_runs_router)
    return app


app = create_app()
