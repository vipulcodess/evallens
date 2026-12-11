"""Schemas for user/org-scoped evaluation runs."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class EvalRunStatus(StrEnum):
    """Lifecycle states for an automated evaluation run."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class EvalRunCreateRequest(BaseModel):
    """Request payload to register a scoped evaluation run."""

    name: str = Field(min_length=1, max_length=160)
    corpus_id: str = Field(default="default", min_length=1, max_length=64)
    dataset_id: str | None = Field(default=None, max_length=128)
    model: str = Field(default="openai/gpt-4o-mini", min_length=1, max_length=160)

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
        return self


class EvalRunRecord(BaseModel):
    """Stored user- or organization-scoped evaluation run record."""

    id: str
    name: str
    corpus_id: str = "default"
    dataset_id: str | None = None
    model: str = "openai/gpt-4o-mini"
    status: EvalRunStatus = EvalRunStatus.QUEUED
    scope_key: str
    created_by: str
    org_id: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
