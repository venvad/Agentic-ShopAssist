"""Sign-in and bearer tokens: app-issued HS256 JWTs for demo users (spec §11)."""

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
import structlog
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from shopassist.api.deps import Deps
from shopassist.config import AuthSettings
from shopassist.domain.ports import UserStore

ALGORITHM = "HS256"
USER_HASH_CHARS = 12

_hasher = PasswordHasher()  # pure configuration: no I/O, safe to build at import
_bearer = HTTPBearer(auto_error=False)  # missing tokens get our problem+json 401


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


async def login(users: UserStore, username: str, password: str) -> None:
    """Check the password, registering `username` with it on the first sign-in.

    Once a username exists only its own password works, so nobody can sign in as another
    demo user. Hashing runs in a thread: Argon2 is deliberately slow.

    Raises:
        HTTPException: 401 when the password is wrong.
    """
    stored = await users.get_password_hash(username)
    if stored is None:
        new_hash = await asyncio.to_thread(_hasher.hash, password)
        if await users.create(username, new_hash):
            return
        # Someone registered this name between the read and the insert: check against theirs.
        stored = await users.get_password_hash(username)
    if stored is None or not await asyncio.to_thread(_password_matches, stored, password):
        msg = "wrong username or password"
        raise unauthorized(msg)


def issue_token(settings: AuthSettings, username: str) -> str:
    if not username:
        msg = "username must not be empty"
        raise ValueError(msg)
    now = datetime.now(UTC)
    claims = {
        "sub": f"user:{username}",
        "iss": settings.issuer,
        "aud": settings.audience,
        "iat": now,
        "exp": now + timedelta(minutes=settings.token_ttl_min),
    }
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)


def verify_token(settings: AuthSettings, token: str) -> str:
    """The token's user ID (`sub`). Raises a 401 `HTTPException` for any invalid token."""
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            audience=settings.audience,
            issuer=settings.issuer,
            options={"require": ["sub", "iss", "aud", "exp"]},
        )
    except jwt.InvalidTokenError as exc:
        msg = "invalid or expired token"
        raise unauthorized(msg) from exc
    user_id: str = claims["sub"]
    if not user_id:
        msg = "invalid or expired token"
        raise unauthorized(msg)
    return user_id


async def current_user(
    deps: Deps,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    if credentials is None:
        msg = "missing bearer token"
        raise unauthorized(msg)
    user_id = verify_token(deps.settings.auth, credentials.credentials)
    user_hash = hashlib.sha256(user_id.encode()).hexdigest()[:USER_HASH_CHARS]
    structlog.contextvars.bind_contextvars(user_hash=user_hash)
    return user_id


CurrentUser = Annotated[str, Depends(current_user)]


def _password_matches(password_hash: str, password: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except VerificationError:
        return False
