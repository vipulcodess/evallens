"""API tests for the POST /api/search hybrid retrieval endpoint."""

from collections.abc import Sequence

from fastapi.testclient import TestClient

from app.services.embeddings import EmbeddingError
from app.services.hybrid_search import HybridSearchService
from app.services.reranker import RerankCandidate, RerankError, RerankResult
from tests.auth_helpers import auth_headers, create_authed_app


class _FailingEmbedder:
    @property
    def dimensions(self) -> int:
        return 8

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError("upstream embedding outage")

    async def embed_query(self, query: str) -> list[float]:
        raise EmbeddingError("upstream embedding outage")


class _FailingReranker:
    @property
    def model_name(self) -> str:
        return "failing-reranker"

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int | None = None,
    ) -> list[RerankResult]:
        raise RerankError("upstream reranker outage")


def test_search_endpoint_returns_rrf_ranked_chunks_and_corpus_filter() -> None:
    """Ingest documents across corpora and verify /api/search returns fused provenance."""
    client = TestClient(create_authed_app())
    headers = auth_headers()

    doc_rag = (
        b"# Hybrid Retrieval\n"
        b"Reciprocal Rank Fusion merges dense vector similarity with BM25 lexical scores.\n\n"
        b"# Citation Provenance\n"
        b"Inline citations map generated claims back to exact source chunk offsets.\n"
    )
    doc_other = (
        b"# Frontend Styling\n"
        b"Tailwind CSS utility classes style the split-pane document viewer.\n"
    )

    resp1 = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("retrieval.md", doc_rag, "text/markdown")},
        data={"corpus_id": "rag-core", "chunk_size": "140", "chunk_overlap": "20"},
    )
    assert resp1.status_code == 201
    rag_doc_id = resp1.json()["id"]

    resp2 = client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("ui.md", doc_other, "text/markdown")},
        data={"corpus_id": "frontend", "chunk_size": "140", "chunk_overlap": "20"},
    )
    assert resp2.status_code == 201

    search_resp = client.post(
        "/api/search",
        headers=headers,
        json={
            "query": "Reciprocal Rank Fusion BM25 dense",
            "corpus_id": "rag-core",
            "top_k": 3,
        },
    )
    assert search_resp.status_code == 200
    payload = search_resp.json()
    assert payload["corpus_id"] == "rag-core"
    assert payload["total_candidates"] >= 2
    assert payload["rrf_k"] == 60
    assert payload["reranked"] is True
    assert payload["reranker_model"] == "local-cross-interaction-v1"
    assert len(payload["results"]) >= 1

    top_hit = payload["results"][0]
    assert top_hit["rank"] == 1
    assert top_hit["document_id"] == rag_doc_id
    assert "Reciprocal Rank Fusion" in top_hit["content"]
    assert top_hit["rrf_score"] > 0.0
    assert top_hit["rerank_score"] is not None
    assert top_hit["pre_rerank_rank"] is not None
    assert top_hit["dense_score"] is not None
    assert top_hit["dense_rank"] is not None
    assert top_hit["bm25_score"] is not None
    assert top_hit["bm25_rank"] is not None
    assert "bm25" in top_hit["matched_terms"]

    no_rerank_resp = client.post(
        "/api/search",
        headers=headers,
        json={
            "query": "Reciprocal Rank Fusion BM25 dense",
            "corpus_id": "rag-core",
            "top_k": 3,
            "rerank": False,
        },
    )
    assert no_rerank_resp.status_code == 200
    no_rerank_payload = no_rerank_resp.json()
    assert no_rerank_payload["reranked"] is False
    assert no_rerank_payload["reranker_model"] is None
    assert no_rerank_payload["results"][0]["rerank_score"] is None
    assert no_rerank_payload["results"][0]["pre_rerank_rank"] is None

    # Deleting the document removes its chunks from search immediately.
    del_resp = client.delete(f"/api/documents/{rag_doc_id}", headers=headers)
    assert del_resp.status_code == 204

    empty_resp = client.post(
        "/api/search",
        headers=headers,
        json={"query": "Reciprocal Rank Fusion", "corpus_id": "rag-core"},
    )
    assert empty_resp.status_code == 200
    assert empty_resp.json()["total_candidates"] == 0
    assert empty_resp.json()["results"] == []


def test_search_endpoint_validation_and_upstream_error_handling() -> None:
    """Invalid requests return 422 and upstream EmbeddingError maps to 502."""
    app = create_authed_app()
    client = TestClient(app)
    headers = auth_headers()

    blank_query = client.post("/api/search", headers=headers, json={"query": "   "})
    assert blank_query.status_code == 422

    zero_weights = client.post(
        "/api/search",
        headers=headers,
        json={"query": "hybrid", "dense_weight": 0.0, "bm25_weight": 0.0},
    )
    assert zero_weights.status_code == 422

    client.post(
        "/api/documents/ingest",
        headers=headers,
        files={"file": ("sample.txt", b"Sample text for embedding failure test.", "text/plain")},
    )
    app.state.hybrid_search_service = HybridSearchService(
        store=app.state.document_store,
        embedder=_FailingEmbedder(),
    )
    failed = client.post("/api/search", headers=headers, json={"query": "sample"})
    assert failed.status_code == 502
    assert "upstream embedding outage" in failed.json()["detail"]

    app.state.hybrid_search_service = HybridSearchService(
        store=app.state.document_store,
        embedder=app.state.embedding_provider,
        reranker=_FailingReranker(),
    )
    rerank_failed = client.post("/api/search", headers=headers, json={"query": "sample"})
    assert rerank_failed.status_code == 502
    assert "upstream reranker outage" in rerank_failed.json()["detail"]
