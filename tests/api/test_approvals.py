"""Approving a paused turn over HTTP."""

import asyncio
from typing import Any
from uuid import uuid4

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage

from shopassist.agents.context import RequestContext
from shopassist.agents.events import PendingApproval
from shopassist.config import LimitsSettings
from shopassist.infra.repositories.threads import ThreadRepository
from shopassist.services.thread_service import LEASE_TTL
from tests.api.conftest import EARBUDS, Api, MakeApi, events
from tests.fakes.llm import delegate_reply, report_reply, tool_call, tool_call_reply

ADD_EARBUDS = tool_call_reply(
    tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}])
)
APPROVE = [{"action_id": "a1", "approved": True}]


async def _paused_turn(
    make_api: MakeApi, limits: LimitsSettings | None = None
) -> tuple[Api, str, dict[str, Any]]:
    """A thread whose turn waits for approval to add the earbuds to the cart."""
    api = await make_api(
        coordinator=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("Added.")],
        workers=[ADD_EARBUDS, report_reply("done", "Cart: Voltix Buds Pro × 1", [EARBUDS.asin])],
        limits=limits,
    )
    thread_id = await api.new_thread()
    stream = events(await api.send(thread_id, "Add the Voltix Buds Pro"))
    assert stream[-1]["type"] == "approval.required"
    return api, thread_id, stream[-1]


async def test_approving_finishes_the_turn_and_adds_to_the_cart(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)
    assert request["actions"][0]["description"] == "Add to cart: 1 × Voltix Buds Pro ($49.99 each)"
    assert await api.lease_owner(thread_id) is None  # a paused turn holds no lease

    thread = await api.client.get(f"/v1/threads/{thread_id}", headers=api.headers())
    response = await api.decide(thread_id, request["interrupt_id"], APPROVE)

    assert thread.json()["pending_approval"]["interrupt_id"] == request["interrupt_id"]
    # The paused turn has no answer yet; the reports and tool calls never join the conversation.
    assert thread.json()["messages"] == [{"role": "user", "text": "Add the Voltix Buds Pro"}]
    stream = events(response)
    assert [e["type"] for e in stream] == [
        "turn.started",
        "tool.call",
        "agent.step",
        "answer.completed",
    ]
    assert stream[-1]["answer"] == "Added."
    cart = (await api.client.get("/v1/cart", headers=api.headers())).json()
    assert [(i["asin"], i["quantity"]) for i in cart["items"]] == [(EARBUDS.asin, 1)]
    assert cart["total"] == "49.99"


async def test_approving_a_reservation_moves_items_out_of_cart_in_stream_and_cart_route(
    make_api: MakeApi,
) -> None:
    add = tool_call_reply(
        tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 3}])
    )
    reserve = tool_call_reply(
        tool_call("reserve_items", "r1", items=[{"asin": EARBUDS.asin, "quantity": 2}])
    )
    api = await make_api(
        coordinator=[
            delegate_reply("cart", f"Add 3 of {EARBUDS.asin}"),
            AIMessage("Added 3."),
            delegate_reply("cart", f"Reserve 2 of {EARBUDS.asin}"),
            AIMessage("Held 2."),
        ],
        workers=[
            add,
            report_reply("done", "Added 3 Voltix Buds Pro.", [EARBUDS.asin]),
            reserve,
            report_reply("done", "Reserved 2 Voltix Buds Pro.", [EARBUDS.asin]),
        ],
    )
    thread_id = await api.new_thread()
    add_paused = events(await api.send(thread_id, "Add 3 Voltix Buds Pro"))[-1]
    await api.decide(thread_id, add_paused["interrupt_id"], APPROVE)

    paused = events(await api.send(thread_id, "Reserve 2 Voltix Buds Pro"))[-1]
    stream = events(
        await api.decide(thread_id, paused["interrupt_id"], [{"action_id": "r1", "approved": True}])
    )

    streamed = stream[-1]["cart"]["reservations"]
    assert [(i["asin"], i["quantity"]) for i in stream[-1]["cart"]["items"]] == [(EARBUDS.asin, 1)]
    assert [(r["asin"], r["title"], r["quantity"]) for r in streamed] == [
        (EARBUDS.asin, "Voltix Buds Pro", 2)
    ]
    cart = (await api.client.get("/v1/cart", headers=api.headers())).json()
    assert [(i["asin"], i["quantity"]) for i in cart["items"]] == [(EARBUDS.asin, 1)]
    assert cart["reservations"] == streamed


async def test_a_second_approval_is_409_stale_and_holds_no_lease(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)
    await api.decide(thread_id, request["interrupt_id"], APPROVE)

    response = await api.decide(thread_id, request["interrupt_id"], APPROVE)

    assert response.status_code == 409
    assert response.json()["code"] == "approval_stale"
    assert await api.lease_owner(thread_id) is None


async def test_answering_again_after_the_turn_failed_is_409_and_adds_once(
    make_api: MakeApi,
) -> None:
    outage = openai.APIConnectionError(request=httpx.Request("POST", "https://llm.invalid"))
    api = await make_api(
        coordinator=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}")],
        workers=[ADD_EARBUDS, outage],
    )
    thread_id = await api.new_thread()
    request = events(await api.send(thread_id, "Add the Voltix Buds Pro"))[-1]
    failed = events(await api.decide(thread_id, request["interrupt_id"], APPROVE))
    assert failed[-1]["code"] == "llm_unavailable"

    thread = await api.client.get(f"/v1/threads/{thread_id}", headers=api.headers())
    again = await api.decide(thread_id, request["interrupt_id"], APPROVE)

    assert thread.json()["pending_approval"] is None
    assert (again.status_code, again.json()["code"]) == (409, "approval_stale")
    cart = (await api.client.get("/v1/cart", headers=api.headers())).json()
    assert [(i["asin"], i["quantity"]) for i in cart["items"]] == [(EARBUDS.asin, 1)]


async def test_an_approval_for_another_interrupt_is_409_stale(make_api: MakeApi) -> None:
    api, thread_id, _ = await _paused_turn(make_api)

    response = await api.decide(thread_id, "not-the-interrupt", APPROVE)

    assert response.status_code == 409
    assert response.json()["code"] == "approval_stale"


async def test_decisions_must_match_the_proposed_actions(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)
    interrupt_id = request["interrupt_id"]

    missing = await api.decide(thread_id, interrupt_id, [{"action_id": "other", "approved": True}])
    duplicate = await api.decide(thread_id, interrupt_id, APPROVE + APPROVE)

    assert (missing.status_code, duplicate.status_code) == (422, 422)
    assert await api.lease_owner(thread_id) is None
    assert (await api.decide(thread_id, interrupt_id, APPROVE)).status_code == 200


async def test_a_rejection_reaches_the_worker_and_nothing_is_added(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)
    rejection = [{"action_id": "a1", "approved": False, "comment": "too pricey"}]

    await api.decide(thread_id, request["interrupt_id"], rejection)

    assert api.workers.sent[-1][-1].content == "User rejected this action. Comment: too pricey"
    cart = (await api.client.get("/v1/cart", headers=api.headers())).json()
    assert cart["items"] == []


async def test_an_approval_does_not_count_against_the_turn_limit(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api, LimitsSettings(turns_per_minute=1))

    response = await api.decide(thread_id, request["interrupt_id"], APPROVE)

    assert response.status_code == 200  # the message that paused the turn used up the limit
    assert events(response)[-1]["type"] == "answer.completed"


async def test_another_users_approval_is_404(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)

    response = await api.client.post(
        f"/v1/threads/{thread_id}/approvals/{request['interrupt_id']}",
        json={"decisions": APPROVE},
        headers=api.headers(user="mallory"),
    )

    assert response.status_code == 404


async def test_an_approval_while_thread_is_busy_is_409_thread_busy(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)
    running = uuid4()
    await ThreadRepository(api.pool).acquire_lease(thread_id, "user:alice", running, LEASE_TTL)

    response = await api.decide(thread_id, request["interrupt_id"], APPROVE)

    assert response.status_code == 409
    assert response.json()["code"] == "thread_busy"
    assert await api.lease_owner(thread_id) == running


async def test_concurrent_approvals_run_only_once(
    make_api: MakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    api, thread_id, request = await _paused_turn(make_api)
    interrupt_id = request["interrupt_id"]
    runner = api.app.state.deps.runner
    read_pending = runner.pending_approval
    first_reading = asyncio.Event()
    first_done = asyncio.Event()
    calls = 0

    async def slow_pending_approval(context: RequestContext) -> PendingApproval | None:
        nonlocal calls
        calls += 1
        call_num = calls
        pending = await read_pending(context)
        if call_num == 1:
            first_reading.set()
            # Pause inside the stale check so a second request without a lease-first guard
            # would also read the active interrupt, then acquire the lease once the first ends.
            await asyncio.sleep(0.05)
        else:
            await first_done.wait()
        return pending

    monkeypatch.setattr(runner, "pending_approval", slow_pending_approval)

    async def first_decide() -> httpx.Response:
        try:
            return await api.decide(thread_id, interrupt_id, APPROVE)
        finally:
            first_done.set()

    async def second_decide() -> httpx.Response:
        await first_reading.wait()
        return await api.decide(thread_id, interrupt_id, APPROVE)

    first, second = await asyncio.gather(first_decide(), second_decide())

    assert (first.status_code, second.status_code) == (200, 409)
    assert events(first)[-1]["answer"] == "Added."
    assert second.json()["code"] == "thread_busy"
    assert calls == 1
    cart = (await api.client.get("/v1/cart", headers=api.headers())).json()
    assert [(i["asin"], i["quantity"]) for i in cart["items"]] == [(EARBUDS.asin, 1)]
    assert await api.lease_owner(thread_id) is None
