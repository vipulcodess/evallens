"""Schemas for citation-grounded RAG Q&A requests, provenance, and SSE events."""

from pydantic import BaseModel, Field, model_validator


class QueryRequest(BaseModel):
    """Request payload for the citation-grounded SSE /api/query endpoint."""

    query: str = Field(min_length=1, max_length=2000)
    corpus_id: str | None = None
    model: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    rerank: bool = True
    rerank_top_n: int | None = Field(default=None, ge=1, le=200)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=32, le=8192)

    @model_validator(mode="after")
    def validate_query_and_weights(self) -> "QueryRequest":
        """Ensure query is non-blank and at least one retrieval modality is enabled."""
        stripped = self.query.strip()
        if not stripped:
            raise ValueError("query must not be blank.")
        self.query = stripped
        if self.model is not None:
            cleaned_model = self.model.strip()
            self.model = cleaned_model if cleaned_model else None
        if self.dense_weight + self.bm25_weight <= 0.0:
            raise ValueError("At least one of dense_weight or bm25_weight must be > 0.")
        return self


class CitationSource(BaseModel):
    """Retrieved chunk mapped to a 1-based inline citation index ([1], [2], ...)."""

    citation_index: int = Field(ge=1)
    chunk_id: str
    document_id: str
    filename: str
    content: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    section_heading: str | None = None
    rrf_score: float = Field(ge=0.0)
    rerank_score: float | None = None
    dense_score: float | None = None
    bm25_score: float | None = None


class CitationSpan(BaseModel):
    """Single inline citation reference extracted from the generated answer text."""

    citation_index: int = Field(ge=1)
    chunk_id: str
    document_id: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    marker: str


class QueryUsage(BaseModel):
    """Token accounting and end-to-end latency telemetry for a query stream."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class SourcesEvent(BaseModel):
    """SSE `sources` payload emitted before answer generation begins."""

    query: str
    corpus_id: str | None = None
    reranked: bool = False
    reranker_model: str | None = None
    sources: list[CitationSource] = Field(default_factory=list)


class TokenEvent(BaseModel):
    """SSE `token` payload emitted for each generated text delta."""

    delta: str


class CitationsEvent(BaseModel):
    """SSE `citations` payload emitted after generation with resolved chunk references."""

    answer: str
    citations: list[CitationSpan] = Field(default_factory=list)
    cited_indices: list[int] = Field(default_factory=list)
    invalid_indices: list[int] = Field(default_factory=list)


class DoneEvent(BaseModel):
    """SSE `done` payload emitted at successful stream completion."""

    model: str
    provider: str
    usage: QueryUsage


class ErrorEvent(BaseModel):
    """SSE `error` payload emitted when generation fails mid-stream."""

    code: str
    message: str
