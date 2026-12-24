"""Tests verifying README.md architecture diagrams, benchmark table, and setup docs."""

from __future__ import annotations

import re
from pathlib import Path

from app.services.model_comparison import OPENROUTER_MODEL_CATALOG

ROOT_DIR = Path(__file__).resolve().parents[2]


def _extract_env_keys(raw: str) -> set[str]:
    keys: set[str] = set()
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        keys.add(stripped.split("=", 1)[0].strip())
    return keys


def test_readme_includes_mermaid_architecture_diagrams() -> None:
    """README.md includes Mermaid system overview and pipeline sequence diagrams."""
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")

    assert "```mermaid" in readme
    assert "flowchart LR" in readme
    assert "sequenceDiagram" in readme
    assert "## Architecture" in readme
    assert "HybridSearchService" in readme
    assert "EvalRunnerService" in readme
    assert "EvalRunStore" in readme


def test_readme_includes_sample_benchmark_table_with_catalog_models() -> None:
    """README.md includes a sample benchmark table referencing catalog models and metrics."""
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")

    assert "## Sample Benchmark Table" in readme
    for heading in [
        "Judge Overall",
        "Faithfulness",
        "Answer Relevance",
        "Context Recall",
        "MRR",
        "Recall@5",
        "p95 Latency",
        "Cost / 1k Queries",
        "Pareto Optimal",
    ]:
        assert heading in readme

    catalog_models = {entry.model for entry in OPENROUTER_MODEL_CATALOG}
    documented_models = [
        model for model in catalog_models if f"`{model}`" in readme
    ]
    assert len(documented_models) >= 5


def test_readme_setup_instructions_align_with_repo_configs() -> None:
    """README.md documents real setup commands, env keys, and deployment files."""
    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")

    assert "## Setup Instructions" in readme
    for command in [
        "uvicorn app.main:app",
        "pnpm dev",
        "make check",
        "docker compose up --build",
        "pnpm build:cloudflare",
        "wrangler deploy --dry-run",
    ]:
        assert command in readme

    for relative_path in [
        ".env.example",
        "Makefile",
        "docker-compose.yml",
        "backend/Dockerfile",
        "frontend/Dockerfile",
        "frontend/wrangler.jsonc",
        "frontend/open-next.config.ts",
        "frontend/.dev.vars.example",
    ]:
        assert (ROOT_DIR / relative_path).exists()

    env_keys = _extract_env_keys((ROOT_DIR / ".env.example").read_text(encoding="utf-8"))
    for key in [
        "EVALLENS_OPENROUTER_API_KEY",
        "EVALLENS_EVAL_DB_PATH",
        "EVALLENS_AUTH_REQUIRED",
        "NEXT_PUBLIC_API_URL",
        "NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY",
        "CLERK_SECRET_KEY",
    ]:
        assert key in env_keys
        assert key in readme

    endpoint_matches = re.findall(r"`(?:GET|POST|PUT|DELETE) (/[^`\s]+)`", readme)
    assert "/api/query" in endpoint_matches
    assert "/api/eval-runs/compare" in endpoint_matches
    assert "/api/eval-runs/diff" in endpoint_matches
