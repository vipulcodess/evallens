"""Schemas for hybrid retrieval requests, score breakdowns, and search hits."""

from pydantic import BaseModel, Field, model_validator

from app.models.document import ChunkMetadata


class HybridSearchRequest(BaseModel):
    """Query parameters for hybrid dense + BM25 search with RRF fusion."""

    query: str = Field(min_length=1, max_length=2000)
    corpus_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    rerank: bool = True
    rerank_top_n: int | None = Field(default=None, ge=1, le=200)

    @model_validator(mode="after")
    def validate_query_and_weights(self) -> "HybridSearchRequest":
        """Ensure query is non-blank and at least one retrieval modality is enabled."""
        stripped = self.query.strip()
        if not stripped:
            raise ValueError("query must not be blank.")
        self.query = stripped
        if self.dense_weight + self.bm25_weight <= 0.0:
            raise ValueError("At least one of dense_weight or bm25_weight must be > 0.")
        return self


class SearchHit(BaseModel):
    """Single retrieved chunk with fused RRF and per-modality diagnostic scores."""

    rank: int = Field(ge=1)
    chunk_id: str
    document_id: str
    content: str
    metadata: ChunkMetadata
    rrf_score: float = Field(ge=0.0)
    rerank_score: float | None = None
    pre_rerank_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    dense_rank: int | None = Field(default=None, ge=1)
    bm25_score: float | None = None
    bm25_rank: int | None = Field(default=None, ge=1)
    matched_terms: list[str] = Field(default_factory=list)


class HybridSearchResponse(BaseModel):
    """Hybrid retrieval response payload returned by /api/search."""

    query: str
    corpus_id: str | None = None
    total_candidates: int = Field(ge=0)
    rrf_k: int = Field(ge=1)
    reranked: bool = False
    reranker_model: str | None = None
    results: list[SearchHit] = Field(default_factory=list)
