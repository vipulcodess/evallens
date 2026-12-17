"""Schemas for user/org-scoped evaluation runs and async execution results."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from app.models.query import CitationSpan


class EvalRunStatus(StrEnum):
    """Lifecycle states for an automated evaluation run."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EvalCaseStatus(StrEnum):
    """Execution status for a single golden evaluation case."""

    COMPLETED = "completed"
    FAILED = "failed"


class EvalRunConfig(BaseModel):
    """Retrieval, generation, and concurrency settings for an evaluation run."""

    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=1, le=200)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    dense_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    rerank: bool = True
    rerank_top_n: int | None = Field(default=None, ge=1, le=200)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=32, le=8192)
    max_concurrency: int = Field(default=4, ge=1, le=20)
    judge_enabled: bool = True
    judge_model: str | None = Field(default=None, max_length=160)

    @model_validator(mode="after")
    def validate_weights(self) -> "EvalRunConfig":
        """Ensure at least one retrieval modality is enabled and normalize judge_model."""
        if self.dense_weight + self.bm25_weight <= 0.0:
            raise ValueError("At least one of dense_weight or bm25_weight must be > 0.")
        if self.judge_model is not None:
            cleaned_judge = self.judge_model.strip()
            self.judge_model = cleaned_judge if cleaned_judge else None
        return self


class EvalRetrievedChunk(BaseModel):
    """Compact snapshot of a retrieved chunk passed to the evaluated model."""

    citation_index: int = Field(ge=1)
    chunk_id: str
    document_id: str
    filename: str
    content: str
    rrf_score: float = Field(ge=0.0)
    rerank_score: float | None = None


class JudgeMetricDetail(BaseModel):
    """Score and judge rationale for a single LLM-as-a-judge metric."""

    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    supported_claims: int | None = Field(default=None, ge=0)
    total_claims: int | None = Field(default=None, ge=0)


class EvalCaseRetrievalResult(BaseModel):
    """Deterministic retrieval diagnostics (MRR, Recall@K, hit rank) for a single case."""

    k: int = Field(ge=1)
    mrr: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    recall_at_1: float = Field(ge=0.0, le=1.0)
    recall_at_3: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_5: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_10: float | None = Field(default=None, ge=0.0, le=1.0)
    hit_at_k: float = Field(ge=0.0, le=1.0)
    precision_at_k: float = Field(ge=0.0, le=1.0)
    first_hit_rank: int | None = Field(default=None, ge=1)
    matched_chunk_ids: list[str] = Field(default_factory=list)
    missed_chunk_ids: list[str] = Field(default_factory=list)
    expected_count: int = Field(ge=0)
    retrieved_count: int = Field(ge=0)


class EvalCaseJudgeResult(BaseModel):
    """Structured LLM-as-a-judge evaluation output for a single eval case."""

    judge_provider: str
    judge_model: str
    faithfulness: JudgeMetricDetail | None = None
    answer_relevance: JudgeMetricDetail | None = None
    context_recall: JudgeMetricDetail | None = None
    overall_score: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_latency_ms: float = Field(default=0.0, ge=0.0)
    judge_tokens: int = Field(default=0, ge=0)
    judge_cost_usd: float | None = Field(default=None, ge=0.0)
    error: str | None = None


class EvalCaseResult(BaseModel):
    """Per-question execution output, provenance, telemetry, and scores."""

    case_id: str
    question: str
    expected_answer: str
    expected_source_chunk_ids: list[str] = Field(default_factory=list)
    generated_answer: str = ""
    status: EvalCaseStatus = EvalCaseStatus.COMPLETED
    error: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[EvalRetrievedChunk] = Field(default_factory=list)
    citations: list[CitationSpan] = Field(default_factory=list)
    cited_indices: list[int] = Field(default_factory=list)
    invalid_indices: list[int] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    generation_latency_ms: float = Field(default=0.0, ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    scores: dict[str, float] = Field(default_factory=dict)
    retrieval: EvalCaseRetrievalResult | None = None
    judge: EvalCaseJudgeResult | None = None


class EvalRunCreateRequest(BaseModel):
    """Request payload to register (and optionally execute) a scoped evaluation run."""

    name: str = Field(min_length=1, max_length=160)
    corpus_id: str = Field(default="default", min_length=1, max_length=64)
    dataset_id: str | None = Field(default=None, max_length=128)
    model: str = Field(default="openai/gpt-4o-mini", min_length=1, max_length=160)
    config: EvalRunConfig = Field(default_factory=EvalRunConfig)
    execute: bool = False
    wait: bool = False

    @model_validator(mode="after")
    def validate_fields(self) -> "EvalRunCreateRequest":
        """Strip whitespace and validate non-blank fields."""
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Eval run name must not be blank.")
        self.corpus_id = self.corpus_id.strip() or "default"
        self.model = self.model.strip()
        if not self.model:
            raise ValueError("Model must not be blank.")
        if self.dataset_id is not None:
            cleaned_ds = self.dataset_id.strip()
            self.dataset_id = cleaned_ds if cleaned_ds else None
        if self.execute and not self.dataset_id:
            raise ValueError("dataset_id is required when execute=True.")
        return self


class EvalRunExecuteRequest(BaseModel):
    """Request payload to create and launch an async evaluation run on a golden dataset."""

    dataset_id: str = Field(min_length=1, max_length=128)
    name: str | None = Field(default=None, max_length=160)
    corpus_id: str | None = Field(default=None, max_length=64)
    model: str = Field(default="openai/gpt-4o-mini", min_length=1, max_length=160)
    config: EvalRunConfig = Field(default_factory=EvalRunConfig)
    wait: bool = False

    @model_validator(mode="after")
    def validate_fields(self) -> "EvalRunExecuteRequest":
        """Normalize and validate dataset_id, model, and optional overrides."""
        self.dataset_id = self.dataset_id.strip()
        if not self.dataset_id:
            raise ValueError("dataset_id must not be blank.")
        if self.name is not None:
            cleaned_name = self.name.strip()
            self.name = cleaned_name if cleaned_name else None
        if self.corpus_id is not None:
            cleaned_corpus = self.corpus_id.strip()
            self.corpus_id = cleaned_corpus if cleaned_corpus else None
        self.model = self.model.strip()
        if not self.model:
            raise ValueError("Model must not be blank.")
        return self


class EvalRunTriggerRequest(BaseModel):
    """Optional overrides when triggering execution of an existing queued eval run."""

    model: str | None = Field(default=None, max_length=160)
    config: EvalRunConfig | None = None
    wait: bool = False

    @model_validator(mode="after")
    def validate_model(self) -> "EvalRunTriggerRequest":
        """Strip whitespace from optional model override."""
        if self.model is not None:
            cleaned = self.model.strip()
            if not cleaned:
                raise ValueError("Model override must not be blank.")
            self.model = cleaned
        return self


class EvalRunJudgeRequest(BaseModel):
    """Optional overrides when scoring or re-scoring an existing completed eval run."""

    judge_model: str | None = Field(default=None, max_length=160)

    @model_validator(mode="after")
    def validate_judge_model(self) -> "EvalRunJudgeRequest":
        """Strip whitespace from optional judge_model override."""
        if self.judge_model is not None:
            cleaned = self.judge_model.strip()
            if not cleaned:
                raise ValueError("judge_model override must not be blank.")
            self.judge_model = cleaned
        return self


class EvalRunRecord(BaseModel):
    """Stored user- or organization-scoped evaluation run record."""

    id: str
    name: str
    corpus_id: str = "default"
    dataset_id: str | None = None
    model: str = "openai/gpt-4o-mini"
    provider: str | None = None
    status: EvalRunStatus = EvalRunStatus.QUEUED
    scope_key: str
    created_by: str
    org_id: str | None = None
    config: EvalRunConfig = Field(default_factory=EvalRunConfig)
    total_cases: int = Field(default=0, ge=0)
    completed_cases: int = Field(default=0, ge=0)
    failed_cases: int = Field(default=0, ge=0)
    error: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    case_results: list[EvalCaseResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None


class EvalRunHistoryPoint(BaseModel):
    """Historical evaluation run summary with metric deltas vs. the prior run."""

    run_id: str
    name: str
    corpus_id: str
    dataset_id: str | None = None
    model: str
    provider: str | None = None
    status: EvalRunStatus
    total_cases: int = Field(default=0, ge=0)
    completed_cases: int = Field(default=0, ge=0)
    failed_cases: int = Field(default=0, ge=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    regressed_metrics: list[str] = Field(default_factory=list)
    improved_metrics: list[str] = Field(default_factory=list)
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class EvalRunHistoryResponse(BaseModel):
    """Chronological run timeline and regression summary for historical tracking."""

    dataset_id: str | None = None
    corpus_id: str | None = None
    model: str | None = None
    total_runs: int = Field(default=0, ge=0)
    runs: list[EvalRunHistoryPoint] = Field(default_factory=list)
    latest_run_id: str | None = None
    previous_run_id: str | None = None
    regressed_cases_count: int = Field(default=0, ge=0)
    improved_cases_count: int = Field(default=0, ge=0)


class EvalCaseHistoryEntry(BaseModel):
    """Single historical execution and score snapshot for one golden test case."""

    run_id: str
    run_name: str
    dataset_id: str | None = None
    corpus_id: str
    model: str
    status: EvalCaseStatus
    scores: dict[str, float] = Field(default_factory=dict)
    score_deltas: dict[str, float] = Field(default_factory=dict)
    regressed_metrics: list[str] = Field(default_factory=list)
    improved_metrics: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = None
    recorded_at: datetime


class EvalCaseHistoryResponse(BaseModel):
    """Chronological per-question score history across persisted evaluation runs."""

    case_id: str
    question: str | None = None
    total_entries: int = Field(default=0, ge=0)
    entries: list[EvalCaseHistoryEntry] = Field(default_factory=list)
