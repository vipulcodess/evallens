"""Unit tests for BM25 lexical scoring, dense embeddings, RRF fusion, and HybridSearchService."""

import json
import math
from collections.abc import Sequence

import httpx
import pytest

from app.models.document import (
    ChunkMetadata,
    DocumentChunk,
    DocumentFormat,
    DocumentMetadata,
    DocumentRecord,
)
from app.services.bm25 import BM25Hit, BM25Index, tokenize
from app.services.embeddings import (
    EmbeddingError,
    LocalDenseEmbeddingProvider,
    OpenRouterEmbeddingProvider,
    cosine_similarity,
)
from app.services.hybrid_search import (
    DenseHit,
    HybridSearchService,
    reciprocal_rank_fusion,
)
from app.services.store import DocumentStore


def _make_chunk(
    chunk_id: str,
    content: str,
    *,
    doc_id: str = "doc_1",
    chunk_index: int = 0,
) -> DocumentChunk:
    return DocumentChunk(
        id=chunk_id,
        document_id=doc_id,
        content=content,
        metadata=ChunkMetadata(
            document_id=doc_id,
            filename="notes.md",
            format=DocumentFormat.MARKDOWN,
            chunk_index=chunk_index,
            char_start=0,
            char_end=len(content),
            token_count=len(content.split()),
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
    """Deterministic test embedder recording batch embed calls for cache assertions."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping
        self.embed_texts_calls: list[list[str]] = []

    @property
    def dimensions(self) -> int:
        return 3

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_texts_calls.append(list(texts))
        return [self._mapping.get(text, [0.0, 0.0, 1.0]) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._mapping.get(query, [1.0, 0.0, 0.0])


def test_bm25_scores_exact_and_rare_terms_higher() -> None:
    """BM25 prioritizes rare exact terms and multi-term overlap."""
    chunks = [
        _make_chunk("c1", "Hybrid search uses dense vectors and sparse scoring."),
        _make_chunk("c2", "BM25 lexical scoring matches exact error code ERR_429_RATE_LIMIT."),
        _make_chunk("c3", "General documentation about deployment and logging."),
    ]
    index = BM25Index.from_chunks(chunks)
    assert index.size == 3

    hits = index.search("ERR_429_RATE_LIMIT lexical scoring")
    assert len(hits) == 2
    assert hits[0].chunk_id == "c2"
    assert hits[0].rank == 1
    assert hits[0].score > hits[1].score
    assert "err" in hits[0].matched_terms
    assert "429" in hits[0].matched_terms
    assert "scoring" in hits[0].matched_terms

    assert index.search("nonexistent_token_xyz") == []
    assert BM25Index().search("anything") == []
    assert tokenize("Hello, BM25-v2!") == ["hello", "bm25", "v2"]


def test_bm25_parameter_validation() -> None:
    """BM25Index validates k1 and b bounds."""
    with pytest.raises(ValueError):
        BM25Index(k1=-0.1)
    with pytest.raises(ValueError):
        BM25Index(b=1.5)


async def test_local_dense_embedding_provider_similarity_and_normalization() -> None:
    """LocalDenseEmbeddingProvider emits unit vectors with meaningful cosine similarity."""
    embedder = LocalDenseEmbeddingProvider(dimensions=128)
    vectors = await embedder.embed_texts(
        [
            "Evaluating faithfulness and groundedness in retrieval pipelines.",
            "PostgreSQL connection pool timeout configuration.",
            "",
        ]
    )
    query_vec = await embedder.embed_query("retrieval groundedness evaluation")

    assert len(vectors[0]) == 128
    norm_0 = math.sqrt(sum(x * x for x in vectors[0]))
    assert math.isclose(norm_0, 1.0, rel_tol=1e-6)
    assert vectors[2] == [0.0] * 128

    sim_relevant = cosine_similarity(query_vec, vectors[0])
    sim_irrelevant = cosine_similarity(query_vec, vectors[1])
    assert sim_relevant > sim_irrelevant

    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


async def test_openrouter_embedding_provider_with_mock_transport() -> None:
    """OpenRouterEmbeddingProvider handles out-of-order responses and HTTP failures."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 3.0, 4.0]},
                    {"index": 0, "embedding": [3.0, 4.0, 0.0]},
                ]
            },
        )

    provider = OpenRouterEmbeddingProvider(
        api_key="or-test-key",
        model="openai/text-embedding-3-small",
        transport=httpx.MockTransport(handler),
    )
    vectors = await provider.embed_texts(["first", "second"])

    assert captured["auth"] == "Bearer or-test-key"
    assert captured["body"] == {
        "model": "openai/text-embedding-3-small",
        "input": ["first", "second"],
    }
    assert provider.dimensions == 3
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)
    assert math.isclose(vectors[1][1], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[1][2], 0.8, rel_tol=1e-6)

    failing_provider = OpenRouterEmbeddingProvider(
        api_key="or-test-key",
        transport=httpx.MockTransport(lambda _req: httpx.Response(500, text="boom")),
    )
    with pytest.raises(EmbeddingError):
        await failing_provider.embed_query("test")


def test_reciprocal_rank_fusion_formula_and_weights() -> None:
    """RRF combines ranks with 1/(k+rank) and boosts chunks strong in both lists."""
    dense_hits = [
        DenseHit(chunk_id="c_dense_only", score=0.95, rank=1),
        DenseHit(chunk_id="c_both", score=0.88, rank=2),
    ]
    bm25_hits = [
        BM25Hit(chunk_id="c_bm25_only", score=4.2, rank=1, matched_terms=("rrf",)),
        BM25Hit(chunk_id="c_both", score=3.7, rank=2, matched_terms=("rrf",)),
    ]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)
    assert [item.chunk_id for item in fused] == ["c_both", "c_bm25_only", "c_dense_only"]
    assert math.isclose(fused[0].rrf_score, (1.0 / 62) + (1.0 / 62), rel_tol=1e-9)
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 2
    assert fused[0].matched_terms == ("rrf",)

    bm25_only = reciprocal_rank_fusion(
        dense_hits,
        bm25_hits,
        k=60,
        dense_weight=0.0,
        bm25_weight=1.0,
    )
    assert [item.chunk_id for item in bm25_only] == ["c_bm25_only", "c_both"]
    assert all(item.dense_score is None for item in bm25_only)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(dense_hits, bm25_hits, dense_weight=0.0, bm25_weight=0.0)


async def test_hybrid_search_service_complements_modalities_and_caches_embeddings() -> None:
    """HybridSearchService merges semantic + exact lexical signals and caches chunk vectors."""
    store = DocumentStore()
    c_both = "API gateway throttling rejects bursts with HTTP 429."
    c_semantic = "Backpressure mechanisms protect backend services from traffic surges."
    c_lexical = "Legacy changelog mentions code 429 in unrelated billing job."
    c_other = "Markdown frontmatter parsing extracts author and title."

    _save_doc(store, "doc_a", "ops", [c_both, c_semantic, c_lexical])
    _save_doc(store, "doc_b", "ingestion", [c_other])

    stub_embedder = _StubEmbeddingProvider(
        mapping={
            "gateway throttling 429": [1.0, 0.0, 0.0],
            c_both: [0.92, 0.39, 0.0],
            c_semantic: [0.98, 0.20, 0.0],
            c_lexical: [0.0, 0.0, 1.0],
            c_other: [0.0, 1.0, 0.0],
        }
    )
    service = HybridSearchService(store=store, embedder=stub_embedder, default_rrf_k=60)

    first = await service.search("gateway throttling 429", corpus_id="ops", top_k=3)
    assert first.total_candidates == 3
    assert first.results[0].chunk_id == "doc_a:chunk:0"
    assert first.results[0].dense_rank == 2
    assert first.results[0].bm25_rank == 1
    assert len(stub_embedder.embed_texts_calls) == 1
    assert len(stub_embedder.embed_texts_calls[0]) == 3

    # Second search on unchanged chunks reuses cached embeddings.
    second = await service.search("gateway throttling 429", corpus_id="ops", top_k=2)
    assert len(second.results) == 2
    assert len(stub_embedder.embed_texts_calls) == 1

    # Deleting the document removes it from future search results.
    assert store.delete("doc_a") is True
    after_delete = await service.search("gateway throttling 429", corpus_id="ops", top_k=3)
    assert after_delete.total_candidates == 0
    assert after_delete.results == []
