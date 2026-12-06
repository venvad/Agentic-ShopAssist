"""Approving a paused turn over HTTP (spec §10.6, §11, §14)."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from shopassist.config import LimitsSettings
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


async def test_a_second_approval_is_409_stale_and_holds_no_lease(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)
    await api.decide(thread_id, request["interrupt_id"], APPROVE)

    response = await api.decide(thread_id, request["interrupt_id"], APPROVE)

    assert response.status_code == 409
    assert response.json()["code"] == "approval_stale"
    assert await api.lease_owner(thread_id) is None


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


async def test_an_approval_past_the_turn_limit_is_429_and_holds_no_lease(
    make_api: MakeApi,
) -> None:
    api, thread_id, request = await _paused_turn(make_api, LimitsSettings(turns_per_minute=1))

    response = await api.decide(thread_id, request["interrupt_id"], APPROVE)

    assert response.status_code == 429
    assert await api.lease_owner(thread_id) is None


@pytest.mark.parametrize(
    ("interrupt_id", "decisions", "status"),
    [
        ("not-the-interrupt", APPROVE, 409),
        (None, [{"action_id": "other", "approved": True}], 422),
    ],
    ids=["stale", "wrong-actions"],
)
async def test_a_bad_approval_is_refused_before_it_counts_against_the_limit(
    make_api: MakeApi, interrupt_id: str | None, decisions: list[dict[str, Any]], status: int
) -> None:
    api, thread_id, request = await _paused_turn(make_api, LimitsSettings(turns_per_minute=1))

    response = await api.decide(thread_id, interrupt_id or request["interrupt_id"], decisions)

    assert response.status_code == status  # not 429, although the limit is used up


async def test_another_users_approval_is_404(make_api: MakeApi) -> None:
    api, thread_id, request = await _paused_turn(make_api)

    response = await api.client.post(
        f"/v1/threads/{thread_id}/approvals/{request['interrupt_id']}",
        json={"decisions": APPROVE},
        headers=api.headers(user="mallory"),
    )

    assert response.status_code == 404
