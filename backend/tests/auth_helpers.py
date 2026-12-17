"""Shared RSA keypair and Clerk JWT helpers for backend API tests."""

import base64
import time
from typing import Any

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI

from app.config import Settings
from app.main import create_app
from app.services.auth import ClerkJWTVerifier

_PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PUBLIC_KEY = _PRIVATE_KEY.public_key()

PUBLIC_KEY_PEM: str = _PUBLIC_KEY.public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode("utf-8")


def _b64uint(value: int) -> str:
    raw = value.to_bytes((value.bit_length() + 7) // 8, byteorder="big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def build_jwk(
    public_key: rsa.RSAPublicKey = _PUBLIC_KEY,
    *,
    kid: str = "test-key-1",
) -> dict[str, Any]:
    """Export an RSA public key as a JWK dictionary for JWKS endpoint tests."""
    numbers = public_key.public_numbers()
    return {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": kid,
        "n": _b64uint(numbers.n),
        "e": _b64uint(numbers.e),
    }


def make_clerk_token(
    *,
    user_id: str = "user_test_1",
    org_id: str | None = None,
    org_role: str | None = None,
    org_slug: str | None = None,
    session_id: str = "sess_test_1",
    issuer: str = "https://clerk.evallens.test",
    azp: str | None = "http://localhost:3000",
    exp_offset: int = 300,
    nbf_offset: int = -10,
    kid: str = "test-key-1",
    compact_org: bool = True,
    private_key: rsa.RSAPrivateKey = _PRIVATE_KEY,
) -> str:
    """Sign a test RS256 Clerk-shaped session JWT."""
    now = int(time.time())
    payload: dict[str, Any] = {
        "sub": user_id,
        "sid": session_id,
        "iss": issuer,
        "iat": now,
        "nbf": now + nbf_offset,
        "exp": now + exp_offset,
    }
    if azp is not None:
        payload["azp"] = azp
    if org_id is not None:
        if compact_org:
            org_claim: dict[str, str] = {"id": org_id}
            if org_role is not None:
                org_claim["rol"] = org_role
            if org_slug is not None:
                org_claim["slg"] = org_slug
            payload["o"] = org_claim
        else:
            payload["org_id"] = org_id
            if org_role is not None:
                payload["org_role"] = org_role
            if org_slug is not None:
                payload["org_slug"] = org_slug

    return jwt.encode(
        payload,
        private_key,
        algorithm="RS256",
        headers={"kid": kid},
    )


def auth_headers(
    *,
    user_id: str = "user_test_1",
    org_id: str | None = None,
    org_role: str | None = None,
    org_slug: str | None = None,
) -> dict[str, str]:
    """Build Authorization Bearer headers for a test Clerk session."""
    token = make_clerk_token(
        user_id=user_id,
        org_id=org_id,
        org_role=org_role,
        org_slug=org_slug,
    )
    return {"Authorization": f"Bearer {token}"}


def create_authed_app(*, db_path: str = ":memory:") -> FastAPI:
    """Create a FastAPI app configured with the test RSA public key verifier."""
    app = create_app(settings=Settings(eval_db_path=db_path))
    app.state.clerk_verifier = ClerkJWTVerifier(
        pem_public_key=PUBLIC_KEY_PEM,
        issuer="https://clerk.evallens.test",
        authorized_parties=["http://localhost:3000"],
    )
    return app
