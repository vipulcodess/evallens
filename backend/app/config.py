"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the EvalLens backend service."""

    app_name: str = "EvalLens API"
    app_version: str = "0.1.0"
    environment: str = "development"
    cors_origins: list[str] = ["http://localhost:3000"]
    auth_required: bool = True
    clerk_jwks_url: str = Field(
        default="",
        validation_alias=AliasChoices(
            "clerk_jwks_url",
            "EVALLENS_CLERK_JWKS_URL",
            "CLERK_JWKS_URL",
        ),
    )
    clerk_pem_public_key: str = Field(
        default="",
        validation_alias=AliasChoices(
            "clerk_pem_public_key",
            "EVALLENS_CLERK_PEM_PUBLIC_KEY",
            "CLERK_PEM_PUBLIC_KEY",
            "CLERK_JWT_KEY",
        ),
    )
    clerk_issuer: str = Field(
        default="",
        validation_alias=AliasChoices(
            "clerk_issuer",
            "EVALLENS_CLERK_ISSUER",
            "CLERK_ISSUER",
        ),
    )
    clerk_authorized_parties: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "clerk_authorized_parties",
            "EVALLENS_CLERK_AUTHORIZED_PARTIES",
            "CLERK_AUTHORIZED_PARTIES",
        ),
    )
    clerk_jwks_cache_ttl_seconds: int = 300
    clerk_leeway_seconds: int = 10
    openrouter_api_key: str = ""
    embedding_provider: str = "local"
    embedding_model: str = "openai/text-embedding-3-small"
    embedding_base_url: str = "https://openrouter.ai/api/v1"
    embedding_dimensions: int = 256
    rrf_k: int = 60
    rerank_enabled: bool = True
    rerank_provider: str = "local"
    rerank_model: str = "rerank-v3.5"
    rerank_base_url: str = ""
    rerank_api_key: str = ""
    llm_provider: str = "auto"
    llm_model: str = "openai/gpt-4o-mini"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_timeout_seconds: float = 60.0
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    eval_max_concurrency: int = 4
    eval_judge_provider: str = "auto"
    eval_judge_model: str = ""
    eval_judge_temperature: float = 0.0
    eval_judge_max_tokens: int = 1024
    eval_db_path: str = "data/evallens.db"
    max_upload_bytes: int = 10 * 1024 * 1024
    default_chunk_size: int = 800
    default_chunk_overlap: int = 150

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="EVALLENS_",
        case_sensitive=False,
        populate_by_name=True,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
