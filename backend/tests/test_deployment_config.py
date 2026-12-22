"""Tests validating Docker and Cloudflare deployment configurations."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def test_docker_files_and_compose_are_configured() -> None:
    """Backend/frontend Dockerfiles and Compose file define healthchecks and volumes."""
    backend_dockerfile = (ROOT_DIR / "backend" / "Dockerfile").read_text(encoding="utf-8")
    frontend_dockerfile = (ROOT_DIR / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    compose_yml = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")

    assert "uvicorn app.main:app" in backend_dockerfile
    assert "HEALTHCHECK" in backend_dockerfile
    assert "EVALLENS_EVAL_DB_PATH=/app/data/evallens.db" in backend_dockerfile

    assert "NEXT_OUTPUT=standalone" in frontend_dockerfile
    assert "server.js" in frontend_dockerfile
    assert "HEALTHCHECK" in frontend_dockerfile

    assert "evallens_data:/app/data" in compose_yml
    assert "condition: service_healthy" in compose_yml


def test_cloudflare_worker_configuration_is_valid() -> None:
    """Frontend Wrangler and OpenNext config satisfy Cloudflare Workers defaults."""
    wrangler_path = ROOT_DIR / "frontend" / "wrangler.jsonc"
    open_next_path = ROOT_DIR / "frontend" / "open-next.config.ts"
    dev_vars_example = ROOT_DIR / "frontend" / ".dev.vars.example"
    next_config = (ROOT_DIR / "frontend" / "next.config.ts").read_text(encoding="utf-8")

    assert wrangler_path.exists()
    assert open_next_path.exists()
    assert dev_vars_example.exists()

    wrangler = json.loads(wrangler_path.read_text(encoding="utf-8"))
    assert wrangler["name"] == "evallens-frontend"
    assert wrangler["main"] == ".open-next/worker.js"
    assert "nodejs_compat" in wrangler["compatibility_flags"]
    assert wrangler["assets"]["binding"] == "ASSETS"
    assert wrangler["observability"]["enabled"] is True
    assert wrangler["observability"]["traces"]["enabled"] is True
    assert "initOpenNextCloudflareForDev" in next_config


def test_gitignore_excludes_cloudflare_and_secret_artifacts() -> None:
    """Sensitive and build-generated Cloudflare/Docker artifacts stay ignored."""
    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    for entry in [".dev.vars", ".wrangler/", ".open-next/", ".env"]:
        assert entry in gitignore
