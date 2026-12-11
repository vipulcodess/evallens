"""Schemas for user/org-scoped document corpora."""

import re
from datetime import UTC, datetime

from pydantic import BaseModel, Field, model_validator

_CORPUS_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


class CorpusCreateRequest(BaseModel):
    """Request payload for creating a scoped document corpus."""

    id: str | None = None
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def validate_fields(self) -> "CorpusCreateRequest":
        """Normalize name/description and validate optional explicit corpus slug."""
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Corpus name must not be blank.")
        self.description = self.description.strip()
        if self.id is not None:
            cleaned_id = self.id.strip()
            if not cleaned_id:
                self.id = None
            elif not _CORPUS_ID_RE.fullmatch(cleaned_id):
                raise ValueError(
                    "Corpus id must be 1-64 characters of letters, digits, '.', '_', or '-'."
                )
            else:
                self.id = cleaned_id
        return self


class CorpusRecord(BaseModel):
    """Stored metadata for a user- or organization-scoped document corpus."""

    id: str
    name: str
    description: str = ""
    scope_key: str
    created_by: str
    org_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CorpusSummary(BaseModel):
    """Corpus response payload enriched with document and chunk counts."""

    id: str
    name: str
    description: str = ""
    scope_key: str
    created_by: str
    org_id: str | None = None
    document_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    created_at: datetime
