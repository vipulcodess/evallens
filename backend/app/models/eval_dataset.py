"""Schemas for golden evaluation datasets and expected retrieval/answer cases."""

import re
from datetime import UTC, datetime

from pydantic import BaseModel, Field, model_validator

_DATASET_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def _normalize_string_list(values: list[str]) -> list[str]:
    """Trim whitespace, drop blank entries, and deduplicate while preserving order."""
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        normalized.append(cleaned)
    return normalized


def _validate_unique_case_ids(cases: list["GoldenEvalCaseInput"]) -> None:
    """Reject duplicate explicit case IDs within the same dataset."""
    seen: set[str] = set()
    for case in cases:
        if case.id is None:
            continue
        if case.id in seen:
            raise ValueError(f"Duplicate eval case id '{case.id}' within dataset.")
        seen.add(case.id)


class GoldenEvalCaseInput(BaseModel):
    """Input representation for a single golden evaluation case."""

    id: str | None = Field(default=None, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    expected_answer: str = Field(min_length=1, max_length=16000)
    expected_source_chunk_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def validate_fields(self) -> "GoldenEvalCaseInput":
        """Normalize text fields and deduplicate chunk IDs and tags."""
        if self.id is not None:
            cleaned_id = self.id.strip()
            self.id = cleaned_id if cleaned_id else None

        self.question = self.question.strip()
        if not self.question:
            raise ValueError("Eval case question must not be blank.")

        self.expected_answer = self.expected_answer.strip()
        if not self.expected_answer:
            raise ValueError("Eval case expected_answer must not be blank.")

        self.expected_source_chunk_ids = _normalize_string_list(self.expected_source_chunk_ids)
        self.tags = _normalize_string_list(self.tags)
        self.notes = self.notes.strip()
        return self


class GoldenEvalCase(BaseModel):
    """Materialized golden evaluation case with guaranteed case ID."""

    id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    expected_answer: str = Field(min_length=1, max_length=16000)
    expected_source_chunk_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str = Field(default="", max_length=2000)


class EvalDatasetCreateRequest(BaseModel):
    """Request payload for creating a scoped golden evaluation dataset."""

    id: str | None = None
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=1000)
    corpus_id: str = Field(default="default", min_length=1, max_length=64)
    cases: list[GoldenEvalCaseInput] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_fields(self) -> "EvalDatasetCreateRequest":
        """Normalize metadata, validate optional explicit ID, and verify unique case IDs."""
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Dataset name must not be blank.")

        self.description = self.description.strip()
        self.corpus_id = self.corpus_id.strip() or "default"

        if self.id is not None:
            cleaned_id = self.id.strip()
            if not cleaned_id:
                self.id = None
            elif not _DATASET_ID_RE.fullmatch(cleaned_id):
                raise ValueError(
                    "Dataset id must be 1-64 characters of letters, digits, '.', '_', or '-'."
                )
            else:
                self.id = cleaned_id

        _validate_unique_case_ids(self.cases)
        return self


class EvalDatasetUpdateRequest(BaseModel):
    """Request payload for updating an existing golden evaluation dataset."""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=1000)
    corpus_id: str | None = Field(default=None, min_length=1, max_length=64)
    cases: list[GoldenEvalCaseInput] | None = None

    @model_validator(mode="after")
    def validate_fields(self) -> "EvalDatasetUpdateRequest":
        """Validate and normalize any provided dataset fields."""
        if self.name is not None:
            self.name = self.name.strip()
            if not self.name:
                raise ValueError("Dataset name must not be blank.")
        if self.description is not None:
            self.description = self.description.strip()
        if self.corpus_id is not None:
            self.corpus_id = self.corpus_id.strip() or "default"
        if self.cases is not None:
            _validate_unique_case_ids(self.cases)
        return self


class EvalDatasetRecord(BaseModel):
    """Full stored golden evaluation dataset including all test cases."""

    id: str
    name: str
    description: str = ""
    corpus_id: str = "default"
    cases: list[GoldenEvalCase] = Field(default_factory=list)
    case_count: int = Field(default=0, ge=0)
    scope_key: str
    created_by: str
    org_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvalDatasetSummary(BaseModel):
    """Lightweight summary metadata for listing golden evaluation datasets."""

    id: str
    name: str
    description: str = ""
    corpus_id: str = "default"
    case_count: int = Field(default=0, ge=0)
    scope_key: str
    created_by: str
    org_id: str | None = None
    created_at: datetime
    updated_at: datetime
