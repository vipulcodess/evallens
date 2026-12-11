"""Schemas for Clerk authentication context and user/org tenant scoping."""

from enum import StrEnum

from pydantic import BaseModel


class OwnerType(StrEnum):
    """Ownership scope kind derived from the active Clerk session."""

    USER = "user"
    ORG = "org"


class AuthContext(BaseModel):
    """Authenticated Clerk principal and resolved user/organization scope."""

    user_id: str
    org_id: str | None = None
    org_role: str | None = None
    org_slug: str | None = None
    session_id: str | None = None
    owner_type: OwnerType
    owner_id: str
    scope_key: str
    is_authenticated: bool = True

    @classmethod
    def from_claims(
        cls,
        *,
        user_id: str,
        org_id: str | None = None,
        org_role: str | None = None,
        org_slug: str | None = None,
        session_id: str | None = None,
    ) -> "AuthContext":
        """Build an AuthContext scoped to the active org if present, else personal user."""
        clean_org_id = org_id.strip() if org_id else None
        if clean_org_id:
            return cls(
                user_id=user_id,
                org_id=clean_org_id,
                org_role=org_role,
                org_slug=org_slug,
                session_id=session_id,
                owner_type=OwnerType.ORG,
                owner_id=clean_org_id,
                scope_key=f"org:{clean_org_id}",
                is_authenticated=True,
            )
        return cls(
            user_id=user_id,
            org_id=None,
            org_role=None,
            org_slug=None,
            session_id=session_id,
            owner_type=OwnerType.USER,
            owner_id=user_id,
            scope_key=f"user:{user_id}",
            is_authenticated=True,
        )

    @classmethod
    def local_dev(cls) -> "AuthContext":
        """Fallback local development identity when auth_required is disabled."""
        return cls(
            user_id="dev_local",
            owner_type=OwnerType.USER,
            owner_id="dev_local",
            scope_key="user:dev_local",
            is_authenticated=False,
        )
