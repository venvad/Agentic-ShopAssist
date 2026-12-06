from datetime import UTC, datetime, timedelta

import jwt
import pytest
from argon2 import PasswordHasher
from fastapi import HTTPException

from shopassist.api.auth import issue_token, login, verify_token
from shopassist.config import AuthSettings

HASHER = PasswordHasher()


class RacingUserStore:
    """Simulates another request winning username registration between read and insert."""

    def __init__(self, winner_hash: str) -> None:
        self._winner_hash = winner_hash
        self._reads = 0

    async def get_password_hash(self, username: str) -> str | None:
        self._reads += 1
        return None if self._reads == 1 else self._winner_hash

    async def create(self, username: str, password_hash: str) -> bool:
        return False


async def test_registration_race_verifies_against_the_winners_password_hash() -> None:
    winner_hash = HASHER.hash("winner-secret")

    await login(RacingUserStore(winner_hash), "alice", "winner-secret")

    with pytest.raises(HTTPException) as exc:
        await login(RacingUserStore(winner_hash), "alice", "wrong-secret")
    assert exc.value.status_code == 401


def test_issue_and_verify_token_reject_empty_subject() -> None:
    settings = AuthSettings()
    with pytest.raises(ValueError, match="username"):
        issue_token(settings, "")

    token = issue_token(settings, "alice")
    assert verify_token(settings, token) == "user:alice"

    empty_sub = jwt.encode(
        {
            "sub": "",
            "iss": settings.issuer,
            "aud": settings.audience,
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    with pytest.raises(HTTPException) as exc:
        verify_token(settings, empty_sub)
    assert exc.value.status_code == 401
