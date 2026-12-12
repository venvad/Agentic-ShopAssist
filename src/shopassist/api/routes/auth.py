"""`POST /v1/auth/token`: sign in, registering the username on first use."""

import hmac

from fastapi import APIRouter

from shopassist.api.auth import issue_token, login, unauthorized
from shopassist.api.deps import Deps
from shopassist.api.schemas import TokenRequest, TokenResponse

router = APIRouter(prefix="/v1/auth", tags=["auth"])


@router.post("/token")
async def create_token(body: TokenRequest, deps: Deps) -> TokenResponse:
    """A bearer token for `username`. Only holders of the invite access code may sign in."""
    expected = deps.settings.auth.access_code.get_secret_value()
    if not hmac.compare_digest(body.access_code.encode(), expected.encode()):
        msg = "wrong access code"
        raise unauthorized(msg)
    # Counted only after the code matches: otherwise anyone without it could lock a username
    # out, or fill the limiter's table and lock out every new one.
    deps.login_limiter.check(body.username)
    await login(deps.users, body.username, body.password)
    return TokenResponse(
        access_token=issue_token(deps.settings.auth, body.username),
        feedback_enabled=deps.record_feedback is not None,
        expires_in=deps.settings.auth.token_ttl_min * 60,
    )
