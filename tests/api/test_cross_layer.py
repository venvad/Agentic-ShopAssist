"""Cross-layer regressions (API/UI → graph/runner → real Qdrant + Postgres) with no port fakes."""

import asyncio
import dataclasses
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack
from uuid import UUID

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from shopassist.config import Settings
from shopassist.infra.db import Pool, create_pool
from shopassist.infra.qdrant import create_client
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.pipeline import IngestDeps, ingest
from shopassist.ingestion.seed_inventory import seed_inventory
from shopassist.main import create_app
from shopassist.retrieval.embedder import FakeEmbedder
from shopassist.retrieval.sparse import FakeSparseEncoder
from tests.api.conftest import Script, events
from tests.conftest import FIXTURES, DSNs
from tests.fakes.llm import (
    ScriptedChatModel,
    delegate_reply,
    report_reply,
    tool_call,
    tool_call_reply,
)

CHARGER = "B0FIX00005"  # Kestrel PD-65 65W USB-C GaN Charger ($39.99)
HDMI_CABLE = "B0FIX00024"  # Pyra HD-1 HDMI 2.1 Cable 8K 2m ($14.99; seeded stock = 20 total)
PROJECTOR = "B0FIX00028"  # Arden PJ-1 Mini Portable Projector (price=None, unstocked)
PASSWORD = "correct-horse-battery"  # noqa: S105 - throwaway test password

type StartApp = Callable[[Script, Script], Awaitable[tuple[httpx.AsyncClient, ScriptedChatModel]]]


@pytest.fixture
async def start_live_api(
    settings: Settings, pool: Pool, indexed_fixtures: None
) -> AsyncIterator[StartApp]:
    """Boot `create_app` against ingested Qdrant collections and seeded Postgres stock."""
    await seed_inventory(CatalogRepository(pool), InventoryRepository(pool))
    async with AsyncExitStack() as stack:

        async def start(
            coordinator: Script, workers: Script
        ) -> tuple[httpx.AsyncClient, ScriptedChatModel]:
            worker_model = ScriptedChatModel(replies=workers)
            gateway = {
                "router-fast": ScriptedChatModel(replies=coordinator),
                "agent-default": worker_model,
            }
            app = create_app(settings, gateway=gateway)
            await stack.enter_async_context(app.router.lifespan_context(app))
            client = await stack.enter_async_context(
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
            )
            return client, worker_model

        yield start


async def _auth_and_thread(client: httpx.AsyncClient, username: str) -> tuple[dict[str, str], str]:
    token = (
        await client.post(
            "/v1/auth/token",
            json={"username": username, "password": PASSWORD, "access_code": "local-access"},
        )
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    thread_id: str = (await client.post("/v1/threads", headers=headers)).json()["thread_id"]
    return headers, thread_id


async def test_unpriced_product_is_found_in_qdrant_but_unstocked_and_refused_in_postgres(
    start_live_api: StartApp,
) -> None:
    client, workers = await start_live_api(
        [
            delegate_reply("qna", "Find the Arden PJ-1 projector and check its stock"),
            AIMessage("The Arden PJ-1 Mini Portable Projector has no price and is not stocked."),
            delegate_reply("cart", f"Reserve 1 and add 1 of {PROJECTOR}"),
            AIMessage("It cannot be reserved or bought."),
        ],
        [
            tool_call_reply(tool_call("search_products", "s1", query="Arden PJ-1 projector")),
            tool_call_reply(tool_call("check_availability", "c1", asins=[PROJECTOR])),
            report_reply("done", "Arden PJ-1 is unpriced and not stocked.", [PROJECTOR]),
            tool_call_reply(
                tool_call("reserve_items", "r1", items=[{"asin": PROJECTOR, "quantity": 1}]),
                tool_call("add_to_cart", "a1", items=[{"asin": PROJECTOR, "quantity": 1}]),
            ),
            report_reply("failed", "Cannot reserve or buy an unpriced item.", []),
        ],
    )
    alice, thread_id = await _auth_and_thread(client, "alice")

    first = events(
        await client.post(
            f"/v1/threads/{thread_id}/messages", json={"text": "Arden PJ-1 stock?"}, headers=alice
        )
    )[-1]
    assert (first["products"][0]["asin"], first["products"][0]["price"]) == (PROJECTOR, None)
    assert workers.sent[2][-1].content == f"[{PROJECTOR}] not stocked"

    paused = events(
        await client.post(
            f"/v1/threads/{thread_id}/messages", json={"text": "Hold and add it"}, headers=alice
        )
    )[-1]
    assert [a["action_id"] for a in paused["actions"]] == ["a1"]
    assert "price unavailable" in paused["actions"][0]["description"]
    await client.post(
        f"/v1/threads/{thread_id}/approvals/{paused['interrupt_id']}",
        json={"decisions": [{"action_id": "a1", "approved": True}]},
        headers=alice,
    )
    reserve_obs, add_obs = workers.sent[4][-2:]
    assert reserve_obs.content == f"ERROR[not_in_cart]: {PROJECTOR}: requested 1, in cart 0"
    assert str(add_obs.content).startswith("ERROR[not_purchasable]: ")


async def test_reservations_move_cart_items_deplete_stock_and_gate_early_report(
    start_live_api: StartApp,
) -> None:
    early_add = tool_call_reply(
        tool_call("add_to_cart", "a-alice-2", items=[{"asin": HDMI_CABLE, "quantity": 2}]),
        tool_call(
            "WorkerResult", "early", status="done", summary="Added.", references=[HDMI_CABLE]
        ),
    )
    client, workers = await start_live_api(
        [
            delegate_reply("cart", f"Add 18 of {HDMI_CABLE}"),
            AIMessage("Added 18 cables."),
            delegate_reply("cart", f"Reserve 18 of {HDMI_CABLE}"),
            AIMessage("Reserved 18 cables."),
            delegate_reply("cart", f"Add 3 of {HDMI_CABLE}"),
            AIMessage("Not enough stock."),
            delegate_reply("cart", f"Add 2 of {HDMI_CABLE}"),
            AIMessage("Added 2 cables."),
        ],
        [
            tool_call_reply(
                tool_call("add_to_cart", "a-alice-1", items=[{"asin": HDMI_CABLE, "quantity": 18}])
            ),
            report_reply("done", "Added 18 cables.", [HDMI_CABLE]),
            tool_call_reply(
                tool_call("reserve_items", "res-18", items=[{"asin": HDMI_CABLE, "quantity": 18}])
            ),
            report_reply("done", "Reserved 18 cables.", [HDMI_CABLE]),
            tool_call_reply(
                tool_call("add_to_cart", "a-bob", items=[{"asin": HDMI_CABLE, "quantity": 3}])
            ),
            report_reply("failed", "Only 2 left.", []),
            early_add,
            report_reply("done", "Added 2 cables.", [HDMI_CABLE]),
        ],
    )
    alice, alice_thread = await _auth_and_thread(client, "alice")
    bob, bob_thread = await _auth_and_thread(client, "bob")

    add_pause = events(
        await client.post(
            f"/v1/threads/{alice_thread}/messages", json={"text": "Add 18 cables"}, headers=alice
        )
    )[-1]
    await client.post(
        f"/v1/threads/{alice_thread}/approvals/{add_pause['interrupt_id']}",
        json={"decisions": [{"action_id": "a-alice-1", "approved": True}]},
        headers=alice,
    )

    hold = events(
        await client.post(
            f"/v1/threads/{alice_thread}/messages", json={"text": "Hold 18 cables"}, headers=alice
        )
    )[-1]
    await client.post(
        f"/v1/threads/{alice_thread}/approvals/{hold['interrupt_id']}",
        json={"decisions": [{"action_id": "res-18", "approved": True}]},
        headers=alice,
    )
    alice_cart = (await client.get("/v1/cart", headers=alice)).json()
    assert alice_cart["items"] == []
    assert sum(r["quantity"] for r in alice_cart["reservations"]) == 18

    bob_pause = events(
        await client.post(
            f"/v1/threads/{bob_thread}/messages", json={"text": "Add 3 cables"}, headers=bob
        )
    )[-1]
    await client.post(
        f"/v1/threads/{bob_thread}/approvals/{bob_pause['interrupt_id']}",
        json={"decisions": [{"action_id": "a-bob", "approved": True}]},
        headers=bob,
    )
    assert workers.sent[5][-1].content == (
        f"ERROR[insufficient_stock]: {HDMI_CABLE}: requested 3, available 2"
    )
    assert (await client.get("/v1/cart", headers=bob)).json()["items"] == []

    # Worker sent add_to_cart + WorkerResult together: approval still gates the write before
    # Alice takes the remaining 2 unreserved cables.
    alice_pause = events(
        await client.post(
            f"/v1/threads/{alice_thread}/messages", json={"text": "Add 2 cables"}, headers=alice
        )
    )[-1]
    assert (await client.get("/v1/cart", headers=alice)).json()["items"] == []
    done = await client.post(
        f"/v1/threads/{alice_thread}/approvals/{alice_pause['interrupt_id']}",
        json={"decisions": [{"action_id": "a-alice-2", "approved": True}]},
        headers=alice,
    )
    assert events(done)[-1]["cart"]["total"] == "29.98"


def _run_ui() -> None:
    import ui.app as ui_app

    ui_app.main()


def _click(at: AppTest, label: str) -> AppTest:
    return [b for b in at.button if b.label == label][-1].click().run()


def _sign_in_ui(at: AppTest, access_code: str = "local-access") -> AppTest:
    at.text_input[0].set_value("alice")
    at.text_input[1].set_value(PASSWORD)
    at.text_input[2].set_value(access_code)
    return _click(at, "Sign in")


async def _seed_and_clean_qdrant(settings: Settings, *, clean: bool = False) -> None:
    async with create_pool(settings.db) as pool, create_client(settings.qdrant) as qdrant:
        if clean:
            for col in (await qdrant.get_collections()).collections:
                await qdrant.delete_collection(col.name)
            return
        catalog = CatalogRepository(pool)
        await ingest(
            IngestDeps(catalog, qdrant, FakeEmbedder(), FakeSparseEncoder()),
            1,
            FIXTURES / "products.jsonl",
            FIXTURES / "reviews.jsonl",
            qdrant_settings=settings.qdrant,
            review_cap=settings.ingest.max_reviews_per_product,
        )
        await seed_inventory(catalog, InventoryRepository(pool))


def test_ui_round_trips_real_api_schemas_sse_reload_feedback_and_error_recovery(
    settings: Settings, postgres_dsns: DSNs, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_seed_and_clean_qdrant(settings))
    feedback: list[tuple[UUID, int | None, str | None]] = []

    async def record(trace_id: UUID, score: int | None, comment: str | None) -> None:
        feedback.append((trace_id, score, comment))

    gateway = {
        "router-fast": ScriptedChatModel(
            replies=[
                delegate_reply("qna", "Find the PD-65 charger and reviews"),
                AIMessage(f"Buyers like {CHARGER} at $39.99."),
                delegate_reply("cart", f"Add 2 of {CHARGER}"),
                AIMessage("Added 2 chargers."),
            ]
        ),
        "agent-default": ScriptedChatModel(
            replies=[
                tool_call_reply(
                    tool_call("search_products", "s1", query="PD-65"),
                    tool_call("search_reviews", "r1", query="charging", asins=[CHARGER]),
                ),
                report_reply("done", "Kestrel PD-65 ($39.99)", [CHARGER]),
                tool_call_reply(
                    tool_call("add_to_cart", "a1", items=[{"asin": CHARGER, "quantity": 2}])
                ),
                report_reply("done", "Cart: 2 × Kestrel PD-65", [CHARGER]),
            ]
        ),
    }
    app = create_app(settings, gateway=gateway)
    try:
        with TestClient(app) as client:
            app.state.deps = dataclasses.replace(app.state.deps, record_feedback=record)
            monkeypatch.setattr("ui.app.api", lambda: client)

            at = AppTest.from_function(_run_ui).run()
            assert [e.value for e in _sign_in_ui(at, "wrong").error] == ["wrong access code"]
            _sign_in_ui(at)
            thread_id = str(at.query_params["thread"])
            UUID(thread_id)

            # Q&A over SSE: Qdrant search + output_guard title rewrite + `$` escaping + feedback.
            at.chat_input[0].set_value("How is the PD-65 charger?").run()
            assert r"Buyers like Kestrel PD-65 65W USB-C GaN Charger at \$39.99." in "\n".join(
                m.value for m in at.markdown
            )
            at.text_area[0].set_value("Spot on")
            _click(at, "Send")
            assert [(s, c) for _, s, c in feedback] == [(None, "Spot on")]

            # Cart add pauses on ApprovalRequired; reloading `?thread=` restores history + approval.
            at.chat_input[0].set_value("Add 2").run()
            reloaded = AppTest.from_function(_run_ui)
            reloaded.query_params["thread"] = thread_id
            _sign_in_ui(reloaded.run())
            assert reloaded.radio[0].value is None
            assert [b for b in reloaded.button if b.label == "Send"][-1].disabled
            reloaded.radio[0].set_value("Approve").run()
            _click(reloaded, "Send")
            assert r"**Total: \$79.98**" in "\n".join(m.value for m in reloaded.sidebar.markdown)

            # Stale approval in the original tab gets 409 and clears pending; 401 signs out.
            at.radio[0].set_value("Reject").run()
            assert at.text_input[0].label == "Reason (optional)"
            _click(at, "Send")
            assert at.session_state["pending"] is None
            reloaded.session_state["token"] = "invalid-jwt"  # noqa: S105 - invalid test bearer token
            _click(reloaded, "New conversation")
            assert "token" not in reloaded.session_state
    finally:
        with psycopg.connect(postgres_dsns.migrator, autocommit=True) as conn:
            conn.execute(
                "TRUNCATE catalog.products, inventory.warehouses, inventory.stock, "
                "inventory.reservations, commerce.carts, commerce.cart_items, app.users, "
                "app.threads, app.rate_limits CASCADE"
            )
        asyncio.run(_seed_and_clean_qdrant(settings, clean=True))
