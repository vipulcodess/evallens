"""Tests for Clerk RS256 JWT verification and user/org tenant scoping."""

import time
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app
from app.services.auth import ClerkJWTVerifier
from tests.auth_helpers import (
    PUBLIC_KEY_PEM,
    auth_headers,
    build_jwk,
    create_authed_app,
    make_clerk_token,
)


def test_auth_me_returns_personal_and_org_scopes() -> None:
    """GET /api/auth/me resolves personal user scope and Clerk v1/v2 org scopes."""
    app = create_authed_app()
    client = TestClient(app)

    unauthed = client.get("/api/auth/me")
    assert unauthed.status_code == 401
    assert "Bearer" in unauthed.headers.get("www-authenticate", "")

    personal_resp = client.get("/api/auth/me", headers=auth_headers(user_id="user_alice"))
    assert personal_resp.status_code == 200
    assert personal_resp.json() == {
        "user_id": "user_alice",
        "org_id": None,
        "org_role": None,
        "org_slug": None,
        "session_id": "sess_test_1",
        "owner_type": "user",
        "owner_id": "user_alice",
        "scope_key": "user:user_alice",
        "is_authenticated": True,
    }

    # Clerk v2 compact `o` claim
    org_v2_token = make_clerk_token(
        user_id="user_alice",
        org_id="org_acme",
        org_role="org:admin",
        org_slug="acme",
        compact_org=True,
    )
    org_v2_resp = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {org_v2_token}"},
    )
    assert org_v2_resp.status_code == 200
    assert org_v2_resp.json()["owner_type"] == "org"
    assert org_v2_resp.json()["scope_key"] == "org:org_acme"
    assert org_v2_resp.json()["org_role"] == "org:admin"
    assert org_v2_resp.json()["org_slug"] == "acme"

    # Clerk v1 top-level org claims + __session cookie fallback
    org_v1_token = make_clerk_token(
        user_id="user_bob",
        org_id="org_globex",
        org_role="org:member",
        org_slug="globex",
        compact_org=False,
    )
    client.cookies.set("__session", org_v1_token)
    cookie_resp = client.get("/api/auth/me")
    client.cookies.clear()
    assert cookie_resp.status_code == 200
    assert cookie_resp.json()["user_id"] == "user_bob"
    assert cookie_resp.json()["scope_key"] == "org:org_globex"


def test_jwt_validation_rejects_expired_wrong_key_issuer_and_azp() -> None:
    """Expired, wrong-signature, invalid-header, wrong-issuer, and wrong-azp tokens return 401."""
    app = create_authed_app()
    client = TestClient(app)

    assert client.get("/api/auth/me", headers={"Authorization": "Basic abc"}).status_code == 401
    assert (
        client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401
    )

    expired = make_clerk_token(exp_offset=-60)
    assert (
        client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code
        == 401
    )

    not_yet_valid = make_clerk_token(nbf_offset=120, exp_offset=600)
    assert (
        client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {not_yet_valid}"},
        ).status_code
        == 401
    )

    rogue_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = make_clerk_token(private_key=rogue_key)
    assert (
        client.get("/api/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code
        == 401
    )

    wrong_issuer = make_clerk_token(issuer="https://evil.example.com")
    assert (
        client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {wrong_issuer}"},
        ).status_code
        == 401
    )

    wrong_azp = make_clerk_token(azp="https://untrusted.example.com")
    assert (
        client.get("/api/auth/me", headers={"Authorization": f"Bearer {wrong_azp}"}).status_code
        == 401
    )

    # Missing subject claim
    no_sub = jwt.encode(
        {"iss": "https://clerk.evallens.test", "exp": int(time.time()) + 300},
        rogue_key,
        algorithm="RS256",
    )
    assert (
        client.get("/api/auth/me", headers={"Authorization": f"Bearer {no_sub}"}).status_code == 401
    )


async def test_jwks_caching_and_key_rotation() -> None:
    """ClerkJWTVerifier caches JWKS keys and refreshes once when an unknown kid arrives."""
    second_private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    second_public = second_private.public_key()
    fetch_count = 0
    active_keys: list[dict[str, Any]] = [build_jwk(kid="key-1")]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        assert str(request.url) == "https://clerk.evallens.test/.well-known/jwks.json"
        fetch_count += 1
        return httpx.Response(status_code=200, json={"keys": active_keys})

    verifier = ClerkJWTVerifier(
        issuer="https://clerk.evallens.test",
        jwks_cache_ttl_seconds=300,
        transport=httpx.MockTransport(handler),
    )

    token_k1 = make_clerk_token(user_id="user_jwks", kid="key-1")
    ctx1 = await verifier.verify_token(token_k1)
    ctx2 = await verifier.verify_token(token_k1)
    assert ctx1.scope_key == "user:user_jwks"
    assert ctx2.scope_key == "user:user_jwks"
    assert fetch_count == 1  # Served from cache on second call.

    # Simulate Clerk rotating keys to key-2.
    active_keys.append(build_jwk(second_public, kid="key-2"))
    token_k2 = make_clerk_token(
        user_id="user_jwks",
        org_id="org_rotated",
        kid="key-2",
        private_key=second_private,
    )
    ctx3 = await verifier.verify_token(token_k2)
    assert ctx3.scope_key == "org:org_rotated"
    assert fetch_count == 2


def test_dev_auth_override_and_production_fail_closed() -> None:
    """Dev allows optional auth_required=False, while production always enforces auth."""
    dev_app = create_app()
    dev_app.dependency_overrides[get_settings] = lambda: Settings(
        environment="development",
        auth_required=False,
    )
    dev_client = TestClient(dev_app)
    dev_resp = dev_client.get("/api/auth/me")
    assert dev_resp.status_code == 200
    assert dev_resp.json()["scope_key"] == "user:dev_local"
    assert dev_resp.json()["is_authenticated"] is False

    # Production ignores auth_required=False and stays fail-closed.
    prod_app = create_app()
    prod_app.dependency_overrides[get_settings] = lambda: Settings(
        environment="production",
        auth_required=False,
        clerk_pem_public_key=PUBLIC_KEY_PEM,
    )
    prod_client = TestClient(prod_app)
    assert prod_client.get("/api/auth/me").status_code == 401

    # Unconfigured verifier returns 503 when a Bearer token is presented.
    unconfigured_client = TestClient(create_app())
    token = make_clerk_token()
    assert (
        unconfigured_client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        ).status_code
        == 503
    )


def test_documents_and_corpora_are_strictly_user_and_org_scoped() -> None:
    """Documents and corpora are isolated across personal accounts and organizations."""
    client = TestClient(create_authed_app())
    alice_headers = auth_headers(user_id="user_alice")
    bob_headers = auth_headers(user_id="user_bob")
    acme_alice_headers = auth_headers(user_id="user_alice", org_id="org_acme", org_role="org:admin")
    acme_carol_headers = auth_headers(
        user_id="user_carol", org_id="org_acme", org_role="org:member"
    )
    globex_headers = auth_headers(user_id="user_dave", org_id="org_globex", org_role="org:admin")

    # Both Alice personal and Acme org can create a corpus with the same ID "shared-slug".
    c_alice = client.post(
        "/api/corpora",
        headers=alice_headers,
        json={"id": "shared-slug", "name": "Alice Personal Corpus"},
    )
    assert c_alice.status_code == 201
    assert c_alice.json()["scope_key"] == "user:user_alice"

    # Duplicate slug in the same scope returns 409.
    assert (
        client.post(
            "/api/corpora",
            headers=alice_headers,
            json={"id": "shared-slug", "name": "Duplicate"},
        ).status_code
        == 409
    )

    c_acme = client.post(
        "/api/corpora",
        headers=acme_alice_headers,
        json={"id": "shared-slug", "name": "Acme Org Corpus"},
    )
    assert c_acme.status_code == 201
    assert c_acme.json()["scope_key"] == "org:org_acme"
    assert c_acme.json()["org_id"] == "org_acme"

    # Ingest documents into Alice personal and Acme org.
    doc_alice = client.post(
        "/api/documents/ingest",
        headers=alice_headers,
        files={"file": ("alice.txt", b"Alice private salary notes.", "text/plain")},
        data={"corpus_id": "shared-slug"},
    )
    assert doc_alice.status_code == 201
    alice_doc_id = doc_alice.json()["id"]
    assert doc_alice.json()["scope_key"] == "user:user_alice"

    doc_acme = client.post(
        "/api/documents/ingest",
        headers=acme_alice_headers,
        files={"file": ("acme.txt", b"Acme organization engineering handbook.", "text/plain")},
        data={"corpus_id": "shared-slug"},
    )
    assert doc_acme.status_code == 201
    acme_doc_id = doc_acme.json()["id"]
    assert doc_acme.json()["scope_key"] == "org:org_acme"

    # Bob (different personal user) sees nothing.
    assert client.get("/api/documents", headers=bob_headers).json() == []
    assert client.get("/api/corpora", headers=bob_headers).json() == []
    assert client.get(f"/api/documents/{alice_doc_id}", headers=bob_headers).status_code == 404
    assert client.delete(f"/api/documents/{alice_doc_id}", headers=bob_headers).status_code == 404
    assert client.get("/api/corpora/shared-slug", headers=bob_headers).status_code == 404

    # Carol in Acme org sees Acme's corpus and document, NOT Alice's personal document.
    carol_docs = client.get("/api/documents", headers=acme_carol_headers).json()
    assert [d["id"] for d in carol_docs] == [acme_doc_id]
    carol_corpora = client.get("/api/corpora", headers=acme_carol_headers).json()
    assert len(carol_corpora) == 1
    assert carol_corpora[0]["document_count"] == 1
    assert carol_corpora[0]["chunk_count"] >= 1
    assert (
        client.get(f"/api/documents/{alice_doc_id}", headers=acme_carol_headers).status_code == 404
    )

    # Globex org cannot see or delete Acme's corpus/document.
    assert client.get("/api/documents", headers=globex_headers).json() == []
    assert (
        client.delete(
            "/api/corpora/shared-slug?cascade=true",
            headers=globex_headers,
        ).status_code
        == 404
    )

    # Non-empty corpus delete requires cascade=true; cascade only removes that scope's docs.
    assert client.delete("/api/corpora/shared-slug", headers=acme_alice_headers).status_code == 409
    assert (
        client.delete(
            "/api/corpora/shared-slug?cascade=true",
            headers=acme_alice_headers,
        ).status_code
        == 204
    )
    assert (
        client.get(f"/api/documents/{acme_doc_id}", headers=acme_carol_headers).status_code == 404
    )
    # Alice's personal corpus & doc with the exact same slug remain untouched.
    assert client.get(f"/api/documents/{alice_doc_id}", headers=alice_headers).status_code == 200


def test_search_and_query_isolate_identical_corpus_ids_across_tenants() -> None:
    """Hybrid search, BM25 cache, and /api/query SSE never leak across tenants using 'default'."""
    client = TestClient(create_authed_app())
    alice_headers = auth_headers(user_id="user_alice")
    bob_headers = auth_headers(user_id="user_bob")

    client.post(
        "/api/documents/ingest",
        headers=alice_headers,
        files={
            "file": (
                "alice_secret.md",
                b"# Project Orion\nTop secret launch code ALPHA_991 belongs exclusively to Alice.",
                "text/markdown",
            )
        },
        data={"corpus_id": "default"},
    )
    client.post(
        "/api/documents/ingest",
        headers=bob_headers,
        files={
            "file": (
                "bob_secret.md",
                b"# Project Orion\nTop secret launch code BRAVO_772 belongs exclusively to Bob.",
                "text/markdown",
            )
        },
        data={"corpus_id": "default"},
    )

    alice_search = client.post(
        "/api/search",
        headers=alice_headers,
        json={"query": "Project Orion launch code", "corpus_id": "default"},
    )
    assert alice_search.status_code == 200
    alice_contents = " ".join(hit["content"] for hit in alice_search.json()["results"])
    assert "ALPHA_991" in alice_contents
    assert "BRAVO_772" not in alice_contents

    bob_search = client.post(
        "/api/search",
        headers=bob_headers,
        json={"query": "Project Orion launch code", "corpus_id": "default"},
    )
    assert bob_search.status_code == 200
    bob_contents = " ".join(hit["content"] for hit in bob_search.json()["results"])
    assert "BRAVO_772" in bob_contents
    assert "ALPHA_991" not in bob_contents

    alice_query = client.post(
        "/api/query",
        headers=alice_headers,
        json={"query": "What is the Project Orion launch code?", "corpus_id": "default"},
    )
    assert alice_query.status_code == 200
    assert "ALPHA_991" in alice_query.text
    assert "BRAVO_772" not in alice_query.text


def test_eval_runs_are_user_and_org_scoped() -> None:
    """Eval runs are isolated by user/org scope across create, list, get, and delete."""
    client = TestClient(create_authed_app())
    alice_headers = auth_headers(user_id="user_alice")
    acme_alice_headers = auth_headers(user_id="user_alice", org_id="org_acme")
    acme_carol_headers = auth_headers(user_id="user_carol", org_id="org_acme")
    globex_headers = auth_headers(user_id="user_dave", org_id="org_globex")

    personal_run = client.post(
        "/api/eval-runs",
        headers=alice_headers,
        json={
            "name": "Personal Baseline",
            "corpus_id": "default",
            "model": "openai/gpt-4o-mini",
        },
    )
    assert personal_run.status_code == 201
    personal_run_id = personal_run.json()["id"]
    assert personal_run.json()["scope_key"] == "user:user_alice"

    org_run = client.post(
        "/api/eval-runs",
        headers=acme_alice_headers,
        json={
            "name": "Acme Nightly Regression",
            "corpus_id": "prod-docs",
            "dataset_id": "ds_golden_v1",
            "model": "anthropic/claude-3.5-sonnet",
        },
    )
    assert org_run.status_code == 201
    org_run_id = org_run.json()["id"]
    assert org_run.json()["scope_key"] == "org:org_acme"
    assert org_run.json()["org_id"] == "org_acme"

    # Alice personal list only contains personal run; Acme Carol sees only Acme's run.
    assert [r["id"] for r in client.get("/api/eval-runs", headers=alice_headers).json()] == [
        personal_run_id
    ]
    assert [r["id"] for r in client.get("/api/eval-runs", headers=acme_carol_headers).json()] == [
        org_run_id
    ]
    assert client.get("/api/eval-runs", headers=globex_headers).json() == []

    # Cross-scope access returns 404.
    assert (
        client.get(f"/api/eval-runs/{personal_run_id}", headers=acme_carol_headers).status_code
        == 404
    )
    assert client.get(f"/api/eval-runs/{org_run_id}", headers=alice_headers).status_code == 404
    assert client.delete(f"/api/eval-runs/{org_run_id}", headers=globex_headers).status_code == 404

    # Same-org teammate Carol can fetch and delete Acme's eval run.
    assert client.get(f"/api/eval-runs/{org_run_id}", headers=acme_carol_headers).status_code == 200
    assert (
        client.delete(f"/api/eval-runs/{org_run_id}", headers=acme_carol_headers).status_code == 204
    )
    assert client.get(f"/api/eval-runs/{org_run_id}", headers=acme_alice_headers).status_code == 404


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/auth/me"),
        ("GET", "/api/corpora"),
        ("POST", "/api/corpora"),
        ("GET", "/api/documents"),
        ("POST", "/api/documents/ingest"),
        ("POST", "/api/search"),
        ("POST", "/api/query"),
        ("GET", "/api/eval-datasets"),
        ("POST", "/api/eval-datasets"),
        ("POST", "/api/eval-datasets/import"),
        ("GET", "/api/eval-runs"),
        ("GET", "/api/eval-runs/history"),
        ("GET", "/api/eval-runs/cases/case_1/history"),
        ("POST", "/api/eval-runs"),
        ("POST", "/api/eval-runs/execute"),
        ("POST", "/api/eval-runs/run_1/execute"),
        ("POST", "/api/eval-runs/run_1/cancel"),
        ("GET", "/api/eval-runs/run_1/results"),
    ],
)
def test_protected_endpoints_reject_unauthenticated_requests(method: str, path: str) -> None:
    """All protected resource endpoints fail closed with 401 when no credentials are sent."""
    client = TestClient(create_authed_app())
    response = client.request(method, path)
    assert response.status_code == 401
