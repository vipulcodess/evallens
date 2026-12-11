"""Clerk RS256 JWT verification and FastAPI authentication dependencies."""

import asyncio
import time
from collections.abc import Mapping
from typing import Annotated, Any

import httpx
import jwt
from fastapi import Depends, HTTPException, Request, status
from jwt import InvalidTokenError, PyJWK

from app.config import Settings, get_settings
from app.models.auth import AuthContext


class AuthError(Exception):
    """Raised when authentication credentials are missing, invalid, or unverified."""

    def __init__(self, detail: str, *, status_code: int = status.HTTP_401_UNAUTHORIZED) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _normalize_pem(pem_value: str) -> str:
    return pem_value.strip().replace("\\n", "\n")


def _extract_bearer_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header:
        scheme, _, token = auth_header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise AuthError("Invalid Authorization header; expected Bearer token.")
        return token.strip()

    cookie_token = request.cookies.get("__session", "").strip()
    if cookie_token:
        return cookie_token
    return None


def _extract_org_claims(claims: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Extract org_id, org_role, and org_slug from Clerk v2 (`o`) or v1 top-level claims."""
    compact_org = claims.get("o")
    if isinstance(compact_org, Mapping):
        org_id = compact_org.get("id")
        org_role = compact_org.get("rol")
        org_slug = compact_org.get("slg")
        return (
            org_id if isinstance(org_id, str) and org_id.strip() else None,
            org_role if isinstance(org_role, str) and org_role.strip() else None,
            org_slug if isinstance(org_slug, str) and org_slug.strip() else None,
        )

    org_id = claims.get("org_id")
    org_role = claims.get("org_role")
    org_slug = claims.get("org_slug")
    return (
        org_id if isinstance(org_id, str) and org_id.strip() else None,
        org_role if isinstance(org_role, str) and org_role.strip() else None,
        org_slug if isinstance(org_slug, str) and org_slug.strip() else None,
    )


class ClerkJWTVerifier:
    """Verifies Clerk session JWTs using a PEM public key or cached JWKS endpoint."""

    def __init__(
        self,
        *,
        pem_public_key: str = "",
        jwks_url: str = "",
        issuer: str = "",
        authorized_parties: list[str] | None = None,
        jwks_cache_ttl_seconds: int = 300,
        leeway_seconds: int = 10,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._pem_public_key = _normalize_pem(pem_public_key) if pem_public_key.strip() else ""
        clean_issuer = issuer.strip().rstrip("/")
        self._issuer = clean_issuer
        clean_jwks = jwks_url.strip()
        if not clean_jwks and clean_issuer:
            clean_jwks = f"{clean_issuer}/.well-known/jwks.json"
        self._jwks_url = clean_jwks
        self._authorized_parties = [p.strip() for p in (authorized_parties or []) if p.strip()]
        self._jwks_cache_ttl = max(1, jwks_cache_ttl_seconds)
        self._leeway_seconds = max(0, leeway_seconds)
        self._transport = transport

        self._jwks_lock = asyncio.Lock()
        self._jwks_keys: dict[str, Any] = {}
        self._jwks_default_key: Any | None = None
        self._jwks_expires_at: float = 0.0

    @property
    def is_configured(self) -> bool:
        """Return True if either a static PEM key or JWKS URL is available."""
        return bool(self._pem_public_key or self._jwks_url)

    async def _fetch_jwks(self) -> tuple[dict[str, Any], Any | None]:
        if not self._jwks_url:
            raise AuthError(
                "Clerk authentication verifier is not configured.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        try:
            async with httpx.AsyncClient(timeout=10.0, transport=self._transport) as client:
                response = await client.get(self._jwks_url)
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPError as exc:
            raise AuthError(
                f"Failed to fetch Clerk JWKS: {exc}",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc

        raw_keys = payload.get("keys") if isinstance(payload, Mapping) else None
        if not isinstance(raw_keys, list) or not raw_keys:
            raise AuthError(
                "Clerk JWKS response contained no signing keys.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        key_map: dict[str, Any] = {}
        first_key: Any | None = None
        for entry in raw_keys:
            if not isinstance(entry, Mapping):
                continue
            try:
                jwk = PyJWK.from_dict(dict(entry))
            except Exception:
                continue
            if first_key is None:
                first_key = jwk.key
            kid = entry.get("kid")
            if isinstance(kid, str) and kid.strip():
                key_map[kid] = jwk.key

        if first_key is None and not key_map:
            raise AuthError(
                "Clerk JWKS contained no usable RSA keys.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return key_map, first_key

    async def _get_jwks_signing_key(self, kid: str | None, *, force_refresh: bool = False) -> Any:
        async with self._jwks_lock:
            now = time.monotonic()
            cache_valid = not force_refresh and now < self._jwks_expires_at and bool(
                self._jwks_keys or self._jwks_default_key is not None
            )
            if not cache_valid:
                key_map, first_key = await self._fetch_jwks()
                self._jwks_keys = key_map
                self._jwks_default_key = first_key
                self._jwks_expires_at = time.monotonic() + self._jwks_cache_ttl

            if kid and kid in self._jwks_keys:
                return self._jwks_keys[kid]

        if kid and not force_refresh:
            return await self._get_jwks_signing_key(kid, force_refresh=True)

        if kid:
            raise AuthError("Token signing key id (kid) not found in Clerk JWKS.")
        if self._jwks_default_key is None:
            raise AuthError("No signing key available in Clerk JWKS.")
        return self._jwks_default_key

    async def _resolve_signing_key(self, token: str) -> Any:
        if self._pem_public_key:
            return self._pem_public_key
        if not self._jwks_url:
            raise AuthError(
                "Clerk authentication verifier is not configured.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        try:
            header = jwt.get_unverified_header(token)
        except InvalidTokenError as exc:
            raise AuthError(f"Malformed JWT header: {exc}") from exc
        kid = header.get("kid")
        return await self._get_jwks_signing_key(kid if isinstance(kid, str) else None)

    async def verify_token(self, token: str) -> AuthContext:
        """Verify a Clerk session JWT and return the resolved AuthContext."""
        signing_key = await self._resolve_signing_key(token)
        decode_kwargs: dict[str, Any] = {
            "algorithms": ["RS256"],
            "leeway": self._leeway_seconds,
            "options": {"require": ["exp", "sub"]},
        }
        if self._issuer:
            decode_kwargs["issuer"] = self._issuer

        try:
            claims = jwt.decode(token, signing_key, **decode_kwargs)
        except InvalidTokenError as exc:
            raise AuthError(f"Invalid or expired Clerk token: {exc}") from exc

        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject.strip():
            raise AuthError("Token missing valid subject (sub) claim.")

        if self._authorized_parties:
            azp = claims.get("azp")
            if not isinstance(azp, str) or azp not in self._authorized_parties:
                raise AuthError("Token authorized party (azp) is not permitted.")

        org_id, org_role, org_slug = _extract_org_claims(claims)
        session_id = claims.get("sid")
        return AuthContext.from_claims(
            user_id=subject.strip(),
            org_id=org_id,
            org_role=org_role,
            org_slug=org_slug,
            session_id=session_id if isinstance(session_id, str) else None,
        )


def build_clerk_verifier(settings: Settings) -> ClerkJWTVerifier:
    """Construct a ClerkJWTVerifier from application settings."""
    return ClerkJWTVerifier(
        pem_public_key=settings.clerk_pem_public_key,
        jwks_url=settings.clerk_jwks_url,
        issuer=settings.clerk_issuer,
        authorized_parties=settings.clerk_authorized_parties,
        jwks_cache_ttl_seconds=settings.clerk_jwks_cache_ttl_seconds,
        leeway_seconds=settings.clerk_leeway_seconds,
    )


def get_clerk_verifier(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ClerkJWTVerifier:
    """Resolve or lazily initialize the application-scoped ClerkJWTVerifier."""
    verifier = getattr(request.app.state, "clerk_verifier", None)
    if not isinstance(verifier, ClerkJWTVerifier):
        verifier = build_clerk_verifier(settings)
        request.app.state.clerk_verifier = verifier
    return verifier


async def require_auth(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    verifier: Annotated[ClerkJWTVerifier, Depends(get_clerk_verifier)],
) -> AuthContext:
    """FastAPI dependency enforcing Clerk authentication and resolving user/org scope."""
    is_production = settings.environment.strip().lower() == "production"
    enforce_auth = settings.auth_required or is_production

    try:
        token = _extract_bearer_token(request)
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if token is None:
        if not enforce_auth:
            return AuthContext.local_dev()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a Clerk Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return await verifier.verify_token(token)
    except AuthError as exc:
        headers = (
            {"WWW-Authenticate": "Bearer"}
            if exc.status_code == status.HTTP_401_UNAUTHORIZED
            else None
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
            headers=headers,
        ) from exc
