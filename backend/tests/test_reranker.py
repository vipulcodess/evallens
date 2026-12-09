"""Unit tests for cross-interaction rerankers and HybridSearchService reranking."""

import json
from collections.abc import Sequence

import httpx
import pytest

from app.config import Settings
from app.models.document import (
    ChunkMetadata,
    DocumentChunk,
    DocumentFormat,
    DocumentMetadata,
    DocumentRecord,
)
from app.services.hybrid_search import HybridSearchService
from app.services.reranker import (
    HttpRerankerProvider,
    LocalRerankerProvider,
    RerankCandidate,
    RerankError,
    build_reranker_provider,
)
from app.services.store import DocumentStore


def _make_chunk(
    chunk_id: str,
    content: str,
    *,
    doc_id: str = "doc_1",
    chunk_index: int = 0,
    section_heading: str | None = None,
    title: str | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        id=chunk_id,
        document_id=doc_id,
        content=content,
        metadata=ChunkMetadata(
            document_id=doc_id,
            filename=f"{doc_id}.md",
            format=DocumentFormat.MARKDOWN,
            chunk_index=chunk_index,
            char_start=0,
            char_end=len(content),
            token_count=len(content.split()),
            section_heading=section_heading,
            title=title,
        ),
    )


def _save_doc(store: DocumentStore, doc_id: str, corpus_id: str, texts: list[str]) -> None:
    chunks = [
        _make_chunk(f"{doc_id}:chunk:{idx}", text, doc_id=doc_id, chunk_index=idx)
        for idx, text in enumerate(texts)
    ]
    raw = "\n\n".join(texts)
    store.save(
        DocumentRecord(
            id=doc_id,
            corpus_id=corpus_id,
            raw_text=raw,
            metadata=DocumentMetadata(
                filename=f"{doc_id}.md",
                format=DocumentFormat.MARKDOWN,
                size_bytes=len(raw.encode("utf-8")),
                content_hash=f"hash-{doc_id}",
                word_count=len(raw.split()),
                char_count=len(raw),
            ),
            chunks=chunks,
        )
    )


class _StubEmbeddingProvider:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    @property
    def dimensions(self) -> int:
        return 3

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._mapping.get(text, [0.0, 0.0, 1.0]) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._mapping.get(query, [1.0, 0.0, 0.0])


async def test_local_reranker_promotes_phrase_and_proximity_over_scattered_terms() -> None:
    """LocalRerankerProvider ranks tight phrase matches above scattered partial hits."""
    reranker = LocalRerankerProvider()
    candidates = [
        RerankCandidate(
            chunk_id="c_scattered",
            content=(
                "Rate configuration applies per workspace. Later in the pipeline, "
                "an error check runs during handling of limit thresholds for jobs."
            ),
        ),
        RerankCandidate(
            chunk_id="c_partial_spam",
            content="Rate rate rate limit limit limit without recovery or retry details.",
        ),
        RerankCandidate(
            chunk_id="c_exact_tight",
            content=(
                "Configure rate limit error handling with exponential backoff when "
                "OpenRouter returns HTTP 429."
            ),
        ),
    ]

    results = await reranker.rerank("rate limit error handling", candidates)
    assert [r.chunk_id for r in results] == [
        "c_exact_tight",
        "c_scattered",
        "c_partial_spam",
    ]
    assert [r.rank for r in results] == [1, 2, 3]
    assert 0.0 < results[2].score < results[1].score < results[0].score <= 1.0


async def test_local_reranker_heading_boost_and_validation() -> None:
    """Heading alignment breaks ties in favor of matching section metadata."""
    reranker = LocalRerankerProvider()
    candidates = [
        RerankCandidate(
            chunk_id="c_other_heading",
            content="Context recall verifies whether reference facts are retrieved.",
            section_heading="Overview",
            title="Notes",
        ),
        RerankCandidate(
            chunk_id="c_matching_heading",
            content="Context recall verifies whether reference facts are retrieved.",
            section_heading="Context Recall Metric",
            title="Eval Metrics",
        ),
    ]

    results = await reranker.rerank("context recall metric", candidates, top_k=1)
    assert len(results) == 1
    assert results[0].chunk_id == "c_matching_heading"
    assert results[0].rank == 1

    assert await reranker.rerank("context recall", []) == []

    with pytest.raises(ValueError):
        await reranker.rerank("   ", candidates)
    with pytest.raises(ValueError):
        await reranker.rerank("context recall", candidates, top_k=0)


async def test_http_reranker_with_mock_transport_and_errors() -> None:
    """HttpRerankerProvider posts /rerank payloads, sorts results, and raises RerankError."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.94},
                    {"index": 0, "score": 0.31},
                ]
            },
        )

    provider = HttpRerankerProvider(
        api_key="rerank-secret",
        base_url="https://api.example.com/v1/",
        model="rerank-v3.5",
        transport=httpx.MockTransport(handler),
    )
    candidates = [
        RerankCandidate(chunk_id="c0", content="First chunk"),
        RerankCandidate(chunk_id="c1", content="Second chunk"),
    ]
    results = await provider.rerank("second", candidates, top_k=2)

    assert captured["url"] == "https://api.example.com/v1/rerank"
    assert captured["auth"] == "Bearer rerank-secret"
    assert captured["body"] == {
        "model": "rerank-v3.5",
        "query": "second",
        "documents": ["First chunk", "Second chunk"],
        "top_n": 2,
    }
    assert [(r.chunk_id, r.rank, r.score) for r in results] == [
        ("c1", 1, 0.94),
        ("c0", 2, 0.31),
    ]

    bad_status = HttpRerankerProvider(
        api_key="k",
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(lambda _req: httpx.Response(503, text="unavailable")),
    )
    with pytest.raises(RerankError):
        await bad_status.rerank("query", candidates)

    bad_index = HttpRerankerProvider(
        api_key="k",
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"results": [{"index": 9, "relevance_score": 0.5}]},
            )
        ),
    )
    with pytest.raises(RerankError):
        await bad_index.rerank("query", candidates)

    with pytest.raises(ValueError):
        HttpRerankerProvider(api_key=" ", base_url="https://api.example.com/v1")
    with pytest.raises(ValueError):
        HttpRerankerProvider(api_key="k", base_url=" ")


def test_build_reranker_provider_factory() -> None:
    """build_reranker_provider resolves local, http, and disabled configurations."""
    default_provider = build_reranker_provider(Settings())
    assert isinstance(default_provider, LocalRerankerProvider)

    disabled = build_reranker_provider(Settings(rerank_enabled=False))
    assert disabled is None

    none_provider = build_reranker_provider(Settings(rerank_provider="none"))
    assert none_provider is None

    http_provider = build_reranker_provider(
        Settings(
            rerank_provider="http",
            rerank_api_key="secret",
            rerank_base_url="https://rerank.example.com/v1",
            rerank_model="jina-reranker-v2",
        )
    )
    assert isinstance(http_provider, HttpRerankerProvider)
    assert http_provider.model_name == "jina-reranker-v2"


async def test_hybrid_search_service_rerank_reorders_and_preserves_provenance() -> None:
    """Reranking promotes exact phrase hits over higher initial RRF distractors."""
    store = DocumentStore()
    c_distractor = (
        "Citation pipelines track citation metadata and groundedness flags separately "
        "before faith checks run."
    )
    c_gold = (
        "Citation groundedness checks verify that every generated sentence maps to "
        "supporting evidence."
    )
    _save_doc(store, "doc_eval", "evals", [c_distractor, c_gold])

    # Force dense similarity to rank distractor #1, while both tie/compete in BM25
    stub_embedder = _StubEmbeddingProvider(
        mapping={
            "citation groundedness": [1.0, 0.0, 0.0],
            c_distractor: [0.99, 0.14, 0.0],
            c_gold: [0.75, 0.66, 0.0],
        }
    )
    service = HybridSearchService(
        store=store,
        embedder=stub_embedder,
        reranker=LocalRerankerProvider(),
        default_rrf_k=60,
    )

    without_rerank = await service.search("citation groundedness", corpus_id="evals", rerank=False)
    assert without_rerank.reranked is False
    assert without_rerank.reranker_model is None
    assert without_rerank.results[0].chunk_id == "doc_eval:chunk:0"
    assert without_rerank.results[0].rerank_score is None
    assert without_rerank.results[0].pre_rerank_rank is None

    with_rerank = await service.search("citation groundedness", corpus_id="evals", rerank=True)
    assert with_rerank.reranked is True
    assert with_rerank.reranker_model == "local-cross-interaction-v1"
    assert with_rerank.results[0].chunk_id == "doc_eval:chunk:1"
    assert with_rerank.results[0].rank == 1
    assert with_rerank.results[0].pre_rerank_rank == 2
    assert with_rerank.results[0].rerank_score is not None
    assert with_rerank.results[0].rrf_score > 0.0
    assert with_rerank.results[0].dense_rank == 2
