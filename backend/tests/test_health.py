"""Tests for health endpoints and FastAPI app setup."""

from fastapi.testclient import TestClient

from app.main import create_app


def test_api_health_returns_ok() -> None:
    """GET /api/health returns 200 with expected service metadata."""
    client = TestClient(create_app())
    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "EvalLens API"
    assert payload["version"] == "0.1.0"
    assert payload["environment"] == "development"


def test_root_health_alias_returns_ok() -> None:
    """GET /health returns 200 as a liveness alias."""
    client = TestClient(create_app())
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
