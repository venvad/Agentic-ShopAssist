import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from shopassist.config import LLMSettings, Settings
from shopassist.main import create_app


async def _ok() -> None:
    return None


async def _fail() -> None:
    raise ConnectionError


async def _hang() -> None:
    await asyncio.sleep(5)


@pytest.fixture
def app() -> FastAPI:
    # The lifespan isn't run here (no real database or Qdrant); tests set the checks directly.
    return create_app(Settings(_env_file=None, llm=LLMSettings(fake=True)))


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def test_live_is_ok(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_ready_when_all_checks_pass(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.state.readiness_checks = {"postgres": _ok, "qdrant": _ok}

    response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "checks": {"postgres": "ok", "qdrant": "ok"}}


async def test_not_ready_when_check_fails(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.state.readiness_checks = {"postgres": _fail, "qdrant": _ok}

    response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["checks"] == {"postgres": "error", "qdrant": "ok"}


async def test_not_ready_when_check_times_out(app: FastAPI, client: httpx.AsyncClient) -> None:
    app.state.readiness_checks = {"postgres": _ok, "qdrant": _hang}

    response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["checks"]["qdrant"] == "timeout"


async def test_request_id_is_echoed(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live", headers={"X-Request-ID": "abc123"})

    assert response.headers["x-request-id"] == "abc123"


async def test_request_id_is_generated_when_missing(client: httpx.AsyncClient) -> None:
    response = await client.get("/health/live")

    assert len(response.headers["x-request-id"]) == 32


@pytest.mark.parametrize(
    "request_id", ["x" * 65, 'abc" level=error', "abc\tdef"], ids=["too-long", "quote", "tab"]
)
async def test_an_invalid_request_id_is_replaced(
    client: httpx.AsyncClient, request_id: str
) -> None:
    response = await client.get("/health/live", headers={"X-Request-ID": request_id})

    assert response.headers["x-request-id"] != request_id
    assert len(response.headers["x-request-id"]) == 32
