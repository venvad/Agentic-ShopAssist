"""Errors become application/problem+json responses with a stable `code`."""

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from shopassist.api.errors import PROBLEM_JSON, install_error_handlers
from shopassist.domain.errors import (
    ApprovalStale,
    DomainError,
    LLMUnavailableError,
    NotFound,
    RateLimited,
    ThreadBusy,
)

ERRORS: dict[str, Exception] = {
    "not-found": NotFound("thread t1 not found"),
    "stale": ApprovalStale("already answered"),
    "busy": ThreadBusy("already answering"),
    "limited": RateLimited(42),
    "llm": LLMUnavailableError("provider details that must not leak"),
    "bug": RuntimeError("internal details that must not leak"),
    "unauthorized": HTTPException(401, "missing bearer token"),
}


class Body(BaseModel):
    text: str


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/raise/{name}")
    async def raise_error(name: str) -> None:
        raise ERRORS[name]

    @app.post("/body")
    async def body(_body: Body) -> None:
        return None

    # Starlette re-raises unexpected errors after answering them, for the server to log.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.parametrize(
    ("name", "status", "code"),
    [
        ("not-found", 404, "not_found"),
        ("stale", 409, "approval_stale"),
        ("busy", 409, "thread_busy"),
        ("limited", 429, "rate_limited"),
        ("unauthorized", 401, "unauthorized"),
    ],
)
async def test_errors_map_to_status_and_code(
    client: httpx.AsyncClient, name: str, status: int, code: str
) -> None:
    response = await client.get(f"/raise/{name}")

    assert response.status_code == status
    assert response.headers["content-type"] == PROBLEM_JSON
    problem = response.json()
    assert problem["status"] == status
    assert problem["code"] == code
    assert problem["detail"] == str(ERRORS[name].detail if name == "unauthorized" else ERRORS[name])
    assert set(problem) == {"type", "title", "status", "detail", "code"}


async def test_rate_limited_says_when_to_retry(client: httpx.AsyncClient) -> None:
    response = await client.get("/raise/limited")

    assert response.headers["retry-after"] == "42"


@pytest.mark.parametrize("name", ["llm", "bug"], ids=["unexpected-domain-error", "bug"])
async def test_unexpected_errors_are_a_500_without_details(
    client: httpx.AsyncClient, name: str
) -> None:
    response = await client.get(f"/raise/{name}")

    assert response.status_code == 500
    assert response.headers["content-type"] == PROBLEM_JSON
    assert response.json()["code"] == "internal"
    assert "details" not in response.text


async def test_invalid_body_is_422_naming_the_field(client: httpx.AsyncClient) -> None:
    response = await client.post("/body", json={})

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"
    assert "body.text" in response.json()["detail"]


def test_every_domain_error_code_is_unique() -> None:
    codes = [cls.code for cls in DomainError.__subclasses__()]
    assert len(codes) == len(set(codes))
