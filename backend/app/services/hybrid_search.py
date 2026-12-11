"""Hybrid retrieval combining dense vector similarity and BM25 via RRF."""

import asyncio
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from app.models.document import DocumentChunk
from app.models.search import HybridSearchResponse, SearchHit
from app.services.bm25 import BM25Hit, BM25Index
from app.services.embeddings import EmbeddingProvider, cosine_similarity
from app.services.reranker import RerankCandidate, RerankerProvider
from app.services.store import DocumentStore


@dataclass(frozen=True)
class DenseHit:
    """Single dense vector similarity match."""

    chunk_id: str
    score: float
    rank: int


@dataclass(frozen=True)
class FusedCandidate:
    """Combined RRF score and per-modality rank/score provenance for a chunk."""

    chunk_id: str
    rrf_score: float
    dense_score: float | None
    dense_rank: int | None
    bm25_score: float | None
    bm25_rank: int | None
    matched_terms: tuple[str, ...]


def reciprocal_rank_fusion(
    dense_hits: Sequence[DenseHit],
    bm25_hits: Sequence[BM25Hit],
    *,
    k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[FusedCandidate]:
    """Fuse dense vector and BM25 ranked lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum_r (w_r / (k + rank_r(d))) where ranks are 1-based.
    """
    if k < 1:
        raise ValueError("RRF smoothing constant k must be >= 1.")
    if dense_weight < 0.0 or bm25_weight < 0.0:
        raise ValueError("Modality weights must be >= 0.")
    if dense_weight + bm25_weight <= 0.0:
        raise ValueError("At least one modality weight must be > 0.")

    dense_map = {hit.chunk_id: hit for hit in dense_hits} if dense_weight > 0.0 else {}
    bm25_map = {hit.chunk_id: hit for hit in bm25_hits} if bm25_weight > 0.0 else {}

    all_ids = set(dense_map) | set(bm25_map)
    fused: list[FusedCandidate] = []

    for chunk_id in all_ids:
        d_hit = dense_map.get(chunk_id)
        b_hit = bm25_map.get(chunk_id)

        rrf_score = 0.0
        if d_hit is not None:
            rrf_score += dense_weight / (k + d_hit.rank)
        if b_hit is not None:
            rrf_score += bm25_weight / (k + b_hit.rank)

        fused.append(
            FusedCandidate(
                chunk_id=chunk_id,
                rrf_score=rrf_score,
                dense_score=d_hit.score if d_hit is not None else None,
                dense_rank=d_hit.rank if d_hit is not None else None,
                bm25_score=b_hit.score if b_hit is not None else None,
                bm25_rank=b_hit.rank if b_hit is not None else None,
                matched_terms=b_hit.matched_terms if b_hit is not None else (),
            )
        )

    def _sort_key(candidate: FusedCandidate) -> tuple[float, int, str]:
        ranks = [r for r in (candidate.dense_rank, candidate.bm25_rank) if r is not None]
        best_rank = min(ranks) if ranks else 10**9
        return (-candidate.rrf_score, best_rank, candidate.chunk_id)

    fused.sort(key=_sort_key)
    return fused


def _content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class HybridSearchService:
    """Coordinates dense embeddings, BM25 lexical scoring, and RRF over DocumentStore."""

    def __init__(
        self,
        store: DocumentStore,
        embedder: EmbeddingProvider,
        *,
        reranker: RerankerProvider | None = None,
        default_rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._default_rrf_k = default_rrf_k
        self._bm25_k1 = bm25_k1
        self._bm25_b = bm25_b

        self._embed_lock = asyncio.Lock()
        self._embedding_cache: dict[str, tuple[str, list[float]]] = {}
        self._bm25_cache: dict[
            tuple[str | None, str | None], tuple[tuple[tuple[str, str], ...], BM25Index]
        ] = {}

    async def _ensure_chunk_embeddings(
        self,
        chunks: Sequence[DocumentChunk],
    ) -> dict[str, list[float]]:
        """Embed any new or modified chunks and return a map of chunk_id -> vector."""
        async with self._embed_lock:
            digests = {chunk.id: _content_digest(chunk.content) for chunk in chunks}
            missing_chunks = [
                chunk
                for chunk in chunks
                if (
                    chunk.id not in self._embedding_cache
                    or self._embedding_cache[chunk.id][0] != digests[chunk.id]
                )
            ]

            if missing_chunks:
                vectors = await self._embedder.embed_texts(
                    [chunk.content for chunk in missing_chunks]
                )
                for chunk, vector in zip(missing_chunks, vectors, strict=True):
                    self._embedding_cache[chunk.id] = (digests[chunk.id], vector)

            # Prune embeddings whose chunks are no longer in the store at all.
            all_active_ids = {c.id for c in self._store.get_chunks()}
            stale_ids = [cid for cid in self._embedding_cache if cid not in all_active_ids]
            for cid in stale_ids:
                del self._embedding_cache[cid]

            return {chunk.id: self._embedding_cache[chunk.id][1] for chunk in chunks}

    def _get_bm25_index(
        self,
        scope_key: str | None,
        corpus_id: str | None,
        chunks: Sequence[DocumentChunk],
    ) -> BM25Index:
        """Return a cached BM25 index for the scoped corpus snapshot, rebuilding only on change."""
        cache_key = (scope_key, corpus_id)
        signature = tuple((chunk.id, _content_digest(chunk.content)) for chunk in chunks)
        cached = self._bm25_cache.get(cache_key)
        if cached is not None and cached[0] == signature:
            return cached[1]

        index = BM25Index.from_chunks(chunks, k1=self._bm25_k1, b=self._bm25_b)
        self._bm25_cache[cache_key] = (signature, index)
        return index

    async def _dense_search(
        self,
        query: str,
        chunks: Sequence[DocumentChunk],
        candidate_k: int,
    ) -> list[DenseHit]:
        chunk_vectors = await self._ensure_chunk_embeddings(chunks)
        query_vector = await self._embedder.embed_query(query)

        scored: list[tuple[str, float]] = [
            (chunk.id, cosine_similarity(query_vector, chunk_vectors[chunk.id]))
            for chunk in chunks
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            DenseHit(chunk_id=chunk_id, score=score, rank=rank)
            for rank, (chunk_id, score) in enumerate(scored[:candidate_k], start=1)
        ]

    async def search(
        self,
        query: str,
        *,
        scope_key: str | None = None,
        corpus_id: str | None = None,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int | None = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        rerank: bool = True,
        rerank_top_n: int | None = None,
    ) -> HybridSearchResponse:
        """Execute hybrid dense + BM25 search with RRF and optional reranking."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query must not be blank.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if candidate_k < 1:
            raise ValueError("candidate_k must be >= 1.")
        if rerank_top_n is not None and rerank_top_n < 1:
            raise ValueError("rerank_top_n must be >= 1.")

        resolved_rrf_k = rrf_k if rrf_k is not None else self._default_rrf_k
        chunks = self._store.get_chunks(corpus_id=corpus_id, scope_key=scope_key)
        if not chunks:
            return HybridSearchResponse(
                query=clean_query,
                corpus_id=corpus_id,
                total_candidates=0,
                rrf_k=resolved_rrf_k,
                reranked=False,
                reranker_model=None,
                results=[],
            )

        effective_candidate_k = max(candidate_k, top_k)
        dense_hits = (
            await self._dense_search(clean_query, chunks, effective_candidate_k)
            if dense_weight > 0.0
            else []
        )

        bm25_hits: list[BM25Hit] = []
        if bm25_weight > 0.0:
            bm25_index = self._get_bm25_index(scope_key, corpus_id, chunks)
            bm25_hits = bm25_index.search(clean_query, top_k=effective_candidate_k)

        fused = reciprocal_rank_fusion(
            dense_hits,
            bm25_hits,
            k=resolved_rrf_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )

        chunk_by_id = {chunk.id: chunk for chunk in chunks}
        hits: list[SearchHit] = []

        if self._reranker is not None and rerank and fused:
            pool_limit = max(rerank_top_n or effective_candidate_k, top_k)
            candidate_slice = fused[:pool_limit]
            fused_by_id = {item.chunk_id: item for item in candidate_slice}
            pre_rank_by_id = {
                item.chunk_id: idx for idx, item in enumerate(candidate_slice, start=1)
            }
            rerank_inputs = [
                RerankCandidate(
                    chunk_id=item.chunk_id,
                    content=chunk_by_id[item.chunk_id].content,
                    section_heading=chunk_by_id[item.chunk_id].metadata.section_heading,
                    title=chunk_by_id[item.chunk_id].metadata.title,
                )
                for item in candidate_slice
            ]
            reranked_results = await self._reranker.rerank(
                clean_query,
                rerank_inputs,
                top_k=top_k,
            )
            for rank, reranked_item in enumerate(reranked_results[:top_k], start=1):
                fused_item = fused_by_id[reranked_item.chunk_id]
                chunk = chunk_by_id[reranked_item.chunk_id]
                hits.append(
                    SearchHit(
                        rank=rank,
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        content=chunk.content,
                        metadata=chunk.metadata,
                        rrf_score=fused_item.rrf_score,
                        rerank_score=reranked_item.score,
                        pre_rerank_rank=pre_rank_by_id[reranked_item.chunk_id],
                        dense_score=fused_item.dense_score,
                        dense_rank=fused_item.dense_rank,
                        bm25_score=fused_item.bm25_score,
                        bm25_rank=fused_item.bm25_rank,
                        matched_terms=list(fused_item.matched_terms),
                    )
                )
            return HybridSearchResponse(
                query=clean_query,
                corpus_id=corpus_id,
                total_candidates=len(chunks),
                rrf_k=resolved_rrf_k,
                reranked=True,
                reranker_model=self._reranker.model_name,
                results=hits,
            )

        for rank, item in enumerate(fused[:top_k], start=1):
            chunk = chunk_by_id[item.chunk_id]
            hits.append(
                SearchHit(
                    rank=rank,
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    content=chunk.content,
                    metadata=chunk.metadata,
                    rrf_score=item.rrf_score,
                    dense_score=item.dense_score,
                    dense_rank=item.dense_rank,
                    bm25_score=item.bm25_score,
                    bm25_rank=item.bm25_rank,
                    matched_terms=list(item.matched_terms),
                )
            )

        return HybridSearchResponse(
            query=clean_query,
            corpus_id=corpus_id,
            total_candidates=len(chunks),
            rrf_k=resolved_rrf_k,
            reranked=False,
            reranker_model=None,
            results=hits,
        )
