"""Comprehensive unit tests for Reciprocal Rank Fusion (RRF) and hybrid search integration."""

import math
from collections.abc import Sequence

import pytest

from app.models.document import (
    ChunkMetadata,
    DocumentChunk,
    DocumentFormat,
    DocumentMetadata,
    DocumentRecord,
)
from app.services.bm25 import BM25Hit
from app.services.embeddings import LocalDenseEmbeddingProvider
from app.services.hybrid_search import (
    DenseHit,
    HybridSearchService,
    reciprocal_rank_fusion,
)
from app.services.reranker import LocalRerankerProvider
from app.services.store import DocumentStore


def _make_chunk(chunk_id: str, content: str, *, chunk_index: int = 0) -> DocumentChunk:
    return DocumentChunk(
        id=chunk_id,
        document_id="doc_rrf",
        content=content,
        metadata=ChunkMetadata(
            document_id="doc_rrf",
            filename="corpus.md",
            format=DocumentFormat.MARKDOWN,
            chunk_index=chunk_index,
            char_start=0,
            char_end=len(content),
            token_count=len(content.split()),
        ),
    )


def test_rrf_exact_scores_across_smoothing_k_values() -> None:
    """RRF follows w_d/(k+rank_d) + w_b/(k+rank_b) across varied smoothing constants k."""
    dense = [
        DenseHit(chunk_id="a", score=0.95, rank=1),
        DenseHit(chunk_id="b", score=0.82, rank=2),
        DenseHit(chunk_id="c", score=0.70, rank=3),
    ]
    bm25 = [
        BM25Hit(chunk_id="c", score=5.0, rank=1, matched_terms=("rrf",)),
        BM25Hit(chunk_id="b", score=4.1, rank=2, matched_terms=("rrf", "fusion")),
    ]

    for k in (1, 20, 60):
        fused = reciprocal_rank_fusion(dense, bm25, k=k)
        by_id = {item.chunk_id: item for item in fused}
        assert math.isclose(by_id["a"].rrf_score, 1.0 / (k + 1), rel_tol=1e-12)
        assert math.isclose(
            by_id["b"].rrf_score,
            (1.0 / (k + 2)) + (1.0 / (k + 2)),
            rel_tol=1e-12,
        )
        assert math.isclose(
            by_id["c"].rrf_score,
            (1.0 / (k + 3)) + (1.0 / (k + 1)),
            rel_tol=1e-12,
        )

    # For k=1, bm25 rank 1 + dense rank 3 (1/2 + 1/4 = 0.75) beats rank 2+2 (1/3 + 1/3 = 0.667)
    fused_k1 = reciprocal_rank_fusion(dense, bm25, k=1)
    assert [item.chunk_id for item in fused_k1] == ["c", "b", "a"]

    # For k=60, rank 2+2 (2/62 = 0.032258) beats rank 1+3 (1/63 + 1/61 = 0.032266)? Wait:
    # 1/63 + 1/61 = 124 / 3843 = 0.0322664..., while 2/62 = 0.0322580... -> c still wins!
    fused_k60 = reciprocal_rank_fusion(dense, bm25, k=60)
    assert fused_k60[0].chunk_id == "c"
    assert fused_k60[1].chunk_id == "b"
    assert fused_k60[2].chunk_id == "a"


def test_rrf_asymmetric_weights_flip_ranking_order() -> None:
    """Adjusting dense_weight vs bm25_weight shifts fused ranking toward the favored modality."""
    dense = [
        DenseHit(chunk_id="dense_top", score=0.99, rank=1),
        DenseHit(chunk_id="bm25_top", score=0.40, rank=5),
    ]
    bm25 = [
        BM25Hit(chunk_id="bm25_top", score=9.0, rank=1, matched_terms=("exact",)),
        BM25Hit(chunk_id="dense_top", score=1.0, rank=5, matched_terms=()),
    ]

    dense_favored = reciprocal_rank_fusion(dense, bm25, k=10, dense_weight=3.0, bm25_weight=0.5)
    assert [item.chunk_id for item in dense_favored] == ["dense_top", "bm25_top"]

    bm25_favored = reciprocal_rank_fusion(dense, bm25, k=10, dense_weight=0.5, bm25_weight=3.0)
    assert [item.chunk_id for item in bm25_favored] == ["bm25_top", "dense_top"]


def test_rrf_bm25_weight_zero_ignores_lexical_hits() -> None:
    """Setting bm25_weight=0.0 produces a pure dense ranking with null BM25 provenance."""
    dense = [
        DenseHit(chunk_id="d1", score=0.9, rank=1),
        DenseHit(chunk_id="d2", score=0.7, rank=2),
    ]
    bm25 = [
        BM25Hit(chunk_id="b_only", score=10.0, rank=1, matched_terms=("foo",)),
        BM25Hit(chunk_id="d2", score=8.0, rank=2, matched_terms=("bar",)),
    ]

    fused = reciprocal_rank_fusion(dense, bm25, k=60, dense_weight=1.0, bm25_weight=0.0)
    assert [item.chunk_id for item in fused] == ["d1", "d2"]
    for item in fused:
        assert item.bm25_score is None
        assert item.bm25_rank is None
        assert item.matched_terms == ()


def test_rrf_tie_breaking_uses_best_rank_then_chunk_id() -> None:
    """Equal RRF scores break ties by best individual rank, then lexicographical chunk_id."""
    # With k=1 and equal weights:
    # - "c_single_r1" at dense rank 1 only -> score = 1 / (1 + 1) = 0.5, best_rank = 1
    # - "a_dual_r3" at dense rank 3 & bm25 rank 3 -> score = 1/4 + 1/4 = 0.5, best_rank = 3
    # Despite "a_dual_r3" sorting earlier alphabetically, best_rank=1 puts "c_single_r1" first.
    dense_rank_tie = [
        DenseHit(chunk_id="c_single_r1", score=0.95, rank=1),
        DenseHit(chunk_id="a_dual_r3", score=0.60, rank=3),
    ]
    bm25_rank_tie = [
        BM25Hit(chunk_id="a_dual_r3", score=2.0, rank=3, matched_terms=("hit",)),
    ]
    fused_rank_tie = reciprocal_rank_fusion(dense_rank_tie, bm25_rank_tie, k=1)
    assert math.isclose(fused_rank_tie[0].rrf_score, fused_rank_tie[1].rrf_score, rel_tol=1e-12)
    assert [item.chunk_id for item in fused_rank_tie] == ["c_single_r1", "a_dual_r3"]

    # When both RRF score AND best_rank are identical, chunk_id ascending breaks the tie.
    dense_id_tie = [
        DenseHit(chunk_id="chunk_z", score=0.9, rank=1),
        DenseHit(chunk_id="chunk_a", score=0.8, rank=2),
    ]
    bm25_id_tie = [
        BM25Hit(chunk_id="chunk_a", score=5.0, rank=1, matched_terms=("x",)),
        BM25Hit(chunk_id="chunk_z", score=4.0, rank=2, matched_terms=("x",)),
    ]
    fused_id_tie = reciprocal_rank_fusion(dense_id_tie, bm25_id_tie, k=60)
    assert math.isclose(fused_id_tie[0].rrf_score, fused_id_tie[1].rrf_score, rel_tol=1e-12)
    assert [item.chunk_id for item in fused_id_tie] == ["chunk_a", "chunk_z"]


def test_rrf_handles_empty_and_disjoint_lists() -> None:
    """RRF handles empty inputs and completely disjoint dense/BM25 lists cleanly."""
    assert reciprocal_rank_fusion([], []) == []

    dense_only = reciprocal_rank_fusion(
        [DenseHit(chunk_id="d1", score=0.9, rank=1), DenseHit(chunk_id="d2", score=0.8, rank=2)],
        [],
        k=60,
    )
    assert [item.chunk_id for item in dense_only] == ["d1", "d2"]
    assert all(item.bm25_score is None and item.bm25_rank is None for item in dense_only)

    bm25_only = reciprocal_rank_fusion(
        [],
        [BM25Hit(chunk_id="b1", score=3.2, rank=1, matched_terms=("alpha",))],
        k=60,
    )
    assert [item.chunk_id for item in bm25_only] == ["b1"]
    assert bm25_only[0].dense_score is None
    assert bm25_only[0].dense_rank is None
    assert bm25_only[0].matched_terms == ("alpha",)

    disjoint = reciprocal_rank_fusion(
        [DenseHit(chunk_id="d_only", score=0.9, rank=1)],
        [BM25Hit(chunk_id="b_only", score=4.0, rank=1, matched_terms=("term",))],
        k=60,
    )
    assert len(disjoint) == 2
    assert {item.chunk_id for item in disjoint} == {"d_only", "b_only"}


@pytest.mark.parametrize(
    ("kwargs", "error_fragment"),
    [
        ({"k": 0}, "smoothing constant"),
        ({"k": -10}, "smoothing constant"),
        ({"dense_weight": -0.1, "bm25_weight": 1.0}, "weights must be >= 0"),
        ({"dense_weight": 1.0, "bm25_weight": -0.5}, "weights must be >= 0"),
        ({"dense_weight": 0.0, "bm25_weight": 0.0}, "At least one modality weight"),
    ],
)
def test_rrf_validation_errors(kwargs: dict[str, float | int], error_fragment: str) -> None:
    """RRF rejects invalid smoothing constants and invalid modality weights."""
    with pytest.raises(ValueError, match=error_fragment):
        reciprocal_rank_fusion([], [], **kwargs)  # type: ignore[arg-type]


async def test_hybrid_search_service_validation_and_rrf_rerank_provenance() -> None:
    """HybridSearchService validates inputs, supports rerank=False, and tracks pre_rerank_rank."""
    store = DocumentStore()
    texts: Sequence[str] = [
        "Reciprocal Rank Fusion combines dense vectors and BM25 lexical matches.",
        "BM25 scores exact term frequency with length normalization.",
        "Cross-encoder reranking rescores top fused candidates.",
    ]
    chunks = [
        _make_chunk(f"doc_rrf:chunk:{i}", text, chunk_index=i)
        for i, text in enumerate(texts)
    ]
    raw = "\n\n".join(texts)
    store.save(
        DocumentRecord(
            id="doc_rrf",
            corpus_id="c1",
            raw_text=raw,
            metadata=DocumentMetadata(
                filename="corpus.md",
                format=DocumentFormat.MARKDOWN,
                size_bytes=len(raw.encode("utf-8")),
                content_hash="hash-rrf",
                word_count=len(raw.split()),
                char_count=len(raw),
            ),
            chunks=chunks,
        )
    )

    service = HybridSearchService(
        store=store,
        embedder=LocalDenseEmbeddingProvider(dimensions=64),
        reranker=LocalRerankerProvider(),
        default_rrf_k=60,
    )

    with pytest.raises(ValueError, match="query"):
        await service.search("   ")
    with pytest.raises(ValueError, match="top_k"):
        await service.search("rrf", top_k=0)
    with pytest.raises(ValueError, match="candidate_k"):
        await service.search("rrf", candidate_k=0)
    with pytest.raises(ValueError, match="rerank_top_n"):
        await service.search("rrf", rerank_top_n=0)

    unreranked = await service.search(
        "Reciprocal Rank Fusion BM25",
        corpus_id="c1",
        top_k=3,
        rrf_k=25,
        rerank=False,
    )
    assert unreranked.reranked is False
    assert unreranked.reranker_model is None
    assert unreranked.rrf_k == 25
    assert [hit.rank for hit in unreranked.results] == [1, 2, 3]
    assert all(hit.rerank_score is None for hit in unreranked.results)
    # RRF scores strictly non-increasing
    rrf_scores = [hit.rrf_score for hit in unreranked.results]
    assert rrf_scores == sorted(rrf_scores, reverse=True)

    reranked = await service.search(
        "Reciprocal Rank Fusion BM25",
        corpus_id="c1",
        top_k=3,
        rrf_k=25,
        rerank=True,
    )
    assert reranked.reranked is True
    assert reranked.reranker_model is not None
    pre_ranks = {hit.chunk_id: hit.pre_rerank_rank for hit in reranked.results}
    unreranked_ranks = {hit.chunk_id: hit.rank for hit in unreranked.results}
    assert pre_ranks == unreranked_ranks
