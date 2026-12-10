"""Sign-in and bearer tokens."""

from datetime import UTC, datetime, timedelta

import httpx
import jwt
import pytest

from shopassist.api.rate_limit import MAX_ATTEMPTS
from tests.api.conftest import Api, MakeApi

PASSWORD = "correct horse"  # noqa: S105 - a throwaway test account


@pytest.fixture
async def api(make_api: MakeApi) -> Api:
    return await make_api()


async def _sign_in(
    api: Api, username: str, password: str, access_code: str = "local-access"
) -> httpx.Response:
    body = {"username": username, "password": password, "access_code": access_code}
    return await api.client.post("/v1/auth/token", json=body)


def _token(api: Api, **overrides: object) -> str:
    now = datetime.now(UTC)
    claims = {
        "sub": "user:alice",
        "iss": api.settings.auth.issuer,
        "aud": api.settings.auth.audience,
        "exp": now + timedelta(minutes=5),
        **overrides,
    }
    return jwt.encode(claims, api.settings.auth.jwt_secret.get_secret_value(), algorithm="HS256")


async def test_first_sign_in_registers_and_the_token_works(api: Api) -> None:
    response = await _sign_in(api, "alice", PASSWORD)

    assert response.status_code == 200
    body = response.json()
    assert body["expires_in"] == api.settings.auth.token_ttl_min * 60
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    assert (await api.client.get("/v1/cart", headers=headers)).status_code == 200
    assert (await _sign_in(api, "alice", PASSWORD)).status_code == 200


async def test_another_password_for_an_existing_username_is_rejected(api: Api) -> None:
    await _sign_in(api, "alice", PASSWORD)

    response = await _sign_in(api, "alice", "someone else's")

    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"


async def test_a_wrong_access_code_is_rejected(api: Api) -> None:
    response = await _sign_in(api, "alice", PASSWORD, access_code="guess")

    assert response.status_code == 401


async def test_sign_in_attempts_are_limited_per_username(api: Api) -> None:
    for _ in range(MAX_ATTEMPTS):
        await _sign_in(api, "alice", "wrong password")

    response = await _sign_in(api, "alice", PASSWORD)

    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0


async def test_wrong_access_codes_dont_count_against_the_username(api: Api) -> None:
    for _ in range(MAX_ATTEMPTS + 1):
        await _sign_in(api, "alice", PASSWORD, access_code="guess")

    response = await _sign_in(api, "alice", PASSWORD)

    assert response.status_code == 200


@pytest.mark.parametrize(
    "authorization",
    ["", "Bearer not-a-jwt"],
    ids=["missing", "malformed"],
)
async def test_requests_without_a_valid_token_are_401(api: Api, authorization: str) -> None:
    headers = {"Authorization": authorization} if authorization else {}

    response = await api.client.get("/v1/cart", headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "overrides",
    [
        {"exp": datetime.now(UTC) - timedelta(seconds=1)},
        {"aud": "another-api"},
        {"iss": "someone-else"},
    ],
    ids=["expired", "wrong-audience", "wrong-issuer"],
)
async def test_expired_or_foreign_tokens_are_401(api: Api, overrides: dict[str, object]) -> None:
    headers = {"Authorization": f"Bearer {_token(api, **overrides)}"}

    response = await api.client.get("/v1/cart", headers=headers)

    assert response.status_code == 401
