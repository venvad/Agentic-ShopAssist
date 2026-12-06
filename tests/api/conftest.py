"""The real app, lifespan included, on the test containers, with scripted models."""

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx
import pytest
from langchain_core.messages import AIMessage

from shopassist.api.auth import issue_token
from shopassist.config import LimitsSettings, Settings
from shopassist.domain.models import StockLevel
from shopassist.infra.db import Pool
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.seed_inventory import WAREHOUSES
from shopassist.llm.gateway import LLMGateway
from shopassist.main import create_app
from tests.fakes.llm import ScriptedChatModel
from tests.fakes.ports import make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")

type Script = list[AIMessage | Exception]


@dataclass
class Api:
    app: Any  # the ASGI app, for tests that drive it directly
    client: httpx.AsyncClient
    coordinator: ScriptedChatModel
    workers: ScriptedChatModel
    settings: Settings
    pool: Pool

    def headers(self, user: str = "alice") -> dict[str, str]:
        return {"Authorization": f"Bearer {issue_token(self.settings.auth, user)}"}

    async def new_thread(self, user: str = "alice") -> str:
        response = await self.client.post("/v1/threads", headers=self.headers(user))
        assert response.status_code == 201
        thread_id: str = response.json()["thread_id"]
        return thread_id

    async def send(self, thread_id: str, text: str, user: str = "alice") -> httpx.Response:
        return await self.client.post(
            f"/v1/threads/{thread_id}/messages", json={"text": text}, headers=self.headers(user)
        )

    async def decide(
        self, thread_id: str, interrupt_id: str, decisions: list[dict[str, Any]]
    ) -> httpx.Response:
        return await self.client.post(
            f"/v1/threads/{thread_id}/approvals/{interrupt_id}",
            json={"decisions": decisions},
            headers=self.headers(),
        )

    async def lease_owner(self, thread_id: str) -> UUID | None:
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT run_lease_owner FROM app.threads WHERE id = %s", (thread_id,)
            )
            row = await cursor.fetchone()
        assert row is not None
        owner: UUID | None = row["run_lease_owner"]
        return owner


def events(response: httpx.Response) -> list[dict[str, Any]]:
    """The events of a server-sent event stream, in order."""
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


type MakeApi = Callable[..., Awaitable[Api]]


@pytest.fixture
async def make_api(settings: Settings, pool: Pool) -> AsyncIterator[MakeApi]:
    """Start the app with scripted coordinator and worker replies."""
    await CatalogRepository(pool).upsert_many([EARBUDS])
    await InventoryRepository(pool).seed(WAREHOUSES, [StockLevel("wh-east", EARBUDS.asin, 50)])
    async with AsyncExitStack() as stack:

        async def make(
            coordinator: Script | None = None,
            workers: Script | None = None,
            limits: LimitsSettings | None = None,
            coordinator_model: ScriptedChatModel | None = None,
        ) -> Api:
            coordinator_model = coordinator_model or ScriptedChatModel(replies=coordinator or [])
            worker_model = ScriptedChatModel(replies=workers or [])
            gateway = LLMGateway({"router-fast": coordinator_model, "agent-default": worker_model})
            app_settings = settings.model_copy(update={"limits": limits or LimitsSettings()})
            app = create_app(app_settings, gateway=gateway)
            await stack.enter_async_context(app.router.lifespan_context(app))
            client = await stack.enter_async_context(
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
            )
            return Api(app, client, coordinator_model, worker_model, app_settings, pool)

        yield make
