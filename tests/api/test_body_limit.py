"""Request bodies over 16 KB are refused before any route runs (spec §11)."""

from collections.abc import AsyncIterator

import httpx
import pytest

from shopassist.api.errors import PROBLEM_JSON
from shopassist.config import LLMSettings, Settings
from shopassist.main import MAX_BODY_BYTES, create_app

PATH = "/v1/threads/00000000-0000-0000-0000-000000000000/messages"
OVERSIZED = b"x" * (MAX_BODY_BYTES + 1)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    # No lifespan: the limit rejects the body before anything needs the database.
    app = create_app(Settings(_env_file=None, llm=LLMSettings(fake=True)))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def test_a_body_streamed_past_the_limit_is_413_problem_json(
    client: httpx.AsyncClient,
) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield OVERSIZED

    response = await client.post(PATH, content=chunks())

    assert response.status_code == 413
    assert response.headers["content-type"] == PROBLEM_JSON
    assert response.json()["code"] == "payload_too_large"


async def test_a_declared_length_past_the_limit_is_413_in_plain_text(
    client: httpx.AsyncClient,
) -> None:
    # Starlette answers this one itself, before our handlers (see decisions.md, M5).
    response = await client.post(PATH, content=OVERSIZED)

    assert response.status_code == 413
    assert response.headers["content-type"].startswith("text/plain")
