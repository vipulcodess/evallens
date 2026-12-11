"""Authentication introspection endpoint returning active Clerk user/org scope."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.models.auth import AuthContext
from app.services.auth import require_auth

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.get("/me", response_model=AuthContext)
def get_current_auth(
    auth: Annotated[AuthContext, Depends(require_auth)],
) -> AuthContext:
    """Return the authenticated Clerk user and active organization scope."""
    return auth
