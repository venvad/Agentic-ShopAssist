"""The whole chat graph: coordinator, workers, approvals and turns, with scripted models."""

import asyncio
import gc
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import uuid4

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeCancelledError
from langgraph.types import Command

from shopassist.agents.coordinator import EVIDENCE_HEADER, FALLBACK_ANSWER, REFUSAL_ANSWER
from shopassist.agents.graph import (
    EVIDENCE_CHARS,
    ParentGraph,
    _evidence,
    build_graph,
    checkpoint_serializer,
)
from shopassist.agents.state import TurnContext, WorkerResult
from shopassist.config import AgentSettings
from shopassist.domain.errors import LLMUnavailableError
from shopassist.domain.models import LineItem
from tests.fakes.context import fake_context
from tests.fakes.llm import (
    ScriptedChatModel,
    delegate_reply,
    report_reply,
    tool_call,
    tool_call_reply,
)
from tests.fakes.ports import (
    FakeCartStore,
    FakeCatalog,
    FakeIndex,
    FakeInventoryStore,
    make_product,
)

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
HEADPHONES = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")


@dataclass
class Chat:
    graph: ParentGraph
    coordinator: ScriptedChatModel
    workers: ScriptedChatModel  # every worker shares the agent-default model group
    carts: FakeCartStore
    inventory: FakeInventoryStore
    catalog: FakeCatalog
    config: Any  # the run config for this chat's thread

    async def send(self, text: str) -> dict[str, Any]:
        turn = TurnContext(turn_id=str(uuid4()))
        return await self.graph.ainvoke(
            {"messages": [HumanMessage(text)], "turn": turn}, self.config
        )

    async def decide(self, decisions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return await self.graph.ainvoke(Command(resume=decisions), self.config)

    async def interrupt_value(self) -> Any:
        interrupts = (await self.graph.aget_state(self.config)).interrupts
        assert len(interrupts) == 1
        return interrupts[0].value

    def assert_script_used(self) -> None:
        assert self.coordinator.replies == []
        assert self.workers.replies == []


def _chat(
    coordinator: list[AIMessage | Exception],
    workers: list[AIMessage | Exception] | None = None,
    settings: AgentSettings | None = None,
    carts: FakeCartStore | None = None,
    inventory: FakeInventoryStore | None = None,
) -> Chat:
    coordinator_model = ScriptedChatModel(replies=coordinator)
    worker_model = ScriptedChatModel(replies=workers or [])
    gateway = {"router-fast": coordinator_model, "agent-default": worker_model}
    checkpointer = InMemorySaver(serde=checkpoint_serializer())
    graph = build_graph(gateway, settings or AgentSettings(), checkpointer)
    catalog = FakeCatalog([EARBUDS, HEADPHONES])
    carts = carts or FakeCartStore([EARBUDS, HEADPHONES])
    inventory = inventory or FakeInventoryStore(
        {EARBUDS.asin: {"wh-east": 100}, HEADPHONES.asin: {"wh-east": 100}}, carts
    )
    context = fake_context(
        FakeIndex([EARBUDS.asin, HEADPHONES.asin]), catalog, carts=carts, inventory=inventory
    )
    return Chat(
        graph, coordinator_model, worker_model, carts, inventory, catalog, context.to_config()
    )


def _search(call_id: str = "s1") -> AIMessage:
    return tool_call_reply(tool_call("search_products", call_id, query="wireless earbuds"))


def _add(call_id: str, asin: str, quantity: int = 1) -> AIMessage:
    return tool_call_reply(
        tool_call("add_to_cart", call_id, items=[{"asin": asin, "quantity": quantity}])
    )


def _products(sent: list[Any]) -> str:
    """The products-shown block the coordinator was sent (its second system message)."""
    return str(sent[1].content)


async def test_question_is_delegated_to_qna_and_answered_from_its_result() -> None:
    chat = _chat(
        coordinator=[
            delegate_reply("qna", "Find wireless earbuds"),
            AIMessage("The Voltix Buds Pro cost $49.99."),
        ],
        workers=[_search(), report_reply("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin])],
    )

    state = await chat.send("Any good wireless earbuds?")

    chat.assert_script_used()
    assert [m.content for m in state["messages"]] == [
        "Any good wireless earbuds?",
        "The Voltix Buds Pro cost $49.99.",
    ]
    turn = state["turn"]
    assert turn.answer == "The Voltix Buds Pro cost $49.99."
    assert turn.references == [EARBUDS.asin]
    assert HEADPHONES.title not in turn.model_dump_json()
    assert state["product_context"] == {EARBUDS.asin: "Voltix Buds Pro ($49.99)"}
    # The coordinator's second call ends with its delegation and qna's report, after the
    # question, so the model reads the question as handled rather than delegating it again.
    *_, question, delegation, report = chat.coordinator.sent[1]
    assert question.content == "Any good wireless earbuds?"
    assert isinstance(delegation, AIMessage)
    assert [(c["name"], c["args"]) for c in delegation.tool_calls] == [
        ("Delegate", {"agent": "qna", "task": "Find wireless earbuds"})
    ]
    assert isinstance(report, ToolMessage)
    assert report.tool_call_id == delegation.tool_calls[0]["id"]
    # The search also found the headphones, but qna didn't pick them: the coordinator only
    # gets the raw results for the products the report names.
    assert report.content == (
        f"done: Voltix Buds Pro, $49.99\n\n{EVIDENCE_HEADER}\n"
        "[B0EAR00001] Voltix Buds Pro | $49.99 | ★4.5 (120)\n  Bluetooth 5.3; 30 hour battery"
    )


async def test_a_report_that_needs_the_shoppers_input_carries_no_search_results() -> None:
    question = "Do you want in-ear or over-ear?"
    chat = _chat(
        coordinator=[delegate_reply("qna", "Find headphones"), AIMessage(question)],
        workers=[_search(), report_reply("needs_user_input", question, [EARBUDS.asin])],
    )

    await chat.send("Headphones?")

    report = chat.coordinator.sent[1][-1]
    assert isinstance(report, ToolMessage)
    assert report.content == f"needs_user_input: {question}"


def test_search_results_for_the_coordinator_are_capped() -> None:
    entry = "[B0EAR00001] " + "x" * 1000
    many = [f"{entry}{i}" for i in range(8)]
    done = WorkerResult(status="done", summary="Buds", references=[EARBUDS.asin])

    entries = [(HEADPHONES.asin, "unrelated"), *((EARBUDS.asin, entry) for entry in many)]
    message = ToolMessage("display text", tool_call_id="s", artifact={"evidence": entries})
    kept = _evidence(done, [message, message])

    assert kept == many[: EVIDENCE_CHARS // 1014]


async def test_plain_text_worker_finish_cites_retrieved_products_only() -> None:
    chat = _chat(
        coordinator=[delegate_reply("qna", "Find earbuds"), AIMessage("Two options.")],
        workers=[_search(), AIMessage("Voltix Buds Pro or the Over-Ear 700.")],
    )

    state = await chat.send("Earbuds?")

    assert state["turn"].references == [EARBUDS.asin, HEADPHONES.asin]
    assert state["turn"].worker_results[0].result.summary == "Voltix Buds Pro or the Over-Ear 700."


async def test_made_up_references_are_dropped() -> None:
    chat = _chat(
        coordinator=[delegate_reply("qna", "Find earbuds"), AIMessage("Here you go.")],
        workers=[_search(), report_reply("done", "Buds", [EARBUDS.asin, "B0MADEUP01"])],
    )

    state = await chat.send("Earbuds?")

    assert state["turn"].references == [EARBUDS.asin]
    assert "B0MADEUP01" not in state["product_context"]


async def test_coordinator_chains_qna_then_cart() -> None:
    chat = _chat(
        coordinator=[
            delegate_reply("qna", "Find wireless earbuds"),
            delegate_reply("cart", f"Show the cart; the shopper may add {EARBUDS.asin}"),
            AIMessage("Your cart is empty; the Voltix Buds Pro cost $49.99."),
        ],
        workers=[
            _search(),
            report_reply("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin]),
            tool_call_reply(tool_call("get_cart", "g1")),
            report_reply("done", "The cart is empty.", []),
        ],
    )

    state = await chat.send("Find earbuds and show my cart")

    chat.assert_script_used()
    assert [r.agent for r in state["turn"].worker_results] == ["qna", "cart"]
    # Routing to cart, the coordinator already knows the product qna found.
    assert f"- {EARBUDS.asin}: Voltix Buds Pro ($49.99)" in _products(chat.coordinator.sent[1])
    assert state["turn"].coordinator_steps == 3


async def test_follow_up_turn_resolves_product_from_context_without_qna() -> None:
    chat = _chat(
        coordinator=[
            delegate_reply("qna", "Find wireless earbuds"),
            AIMessage("The Voltix Buds Pro cost $49.99."),
            delegate_reply("cart", f"Add 1 of {EARBUDS.asin} to the cart"),
            AIMessage("Added the Voltix Buds Pro to your cart."),
        ],
        workers=[
            _search(),
            report_reply("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin]),
            _add("a1", EARBUDS.asin),
            report_reply("done", "Cart: Voltix Buds Pro × 1", [EARBUDS.asin]),
        ],
    )
    first = await chat.send("Any wireless earbuds?")

    await chat.send("Add them to my cart")
    await chat.decide({"a1": {"approved": True}})
    state = (await chat.graph.aget_state(chat.config)).values

    chat.assert_script_used()
    assert "Voltix Buds Pro ($49.99)" in _products(chat.coordinator.sent[2])
    turn = state["turn"]
    assert turn.turn_id != first["turn"].turn_id
    assert [r.agent for r in turn.worker_results] == ["cart"]  # per-turn data was reset
    assert turn.coordinator_steps == 2
    assert [type(m) for m in state["messages"]] == [HumanMessage, AIMessage] * 2
    assert chat.carts.lines["user:alice"] == {EARBUDS.asin: (1, Decimal("49.99"))}


async def test_approval_resume_runs_add_once_without_repeating_earlier_steps() -> None:
    chat = _chat(
        coordinator=[
            delegate_reply("cart", f"Add 2 of {EARBUDS.asin}"),
            AIMessage("Added 2 Voltix Buds Pro."),
        ],
        workers=[
            tool_call_reply(tool_call("get_cart", "g1")),
            _add("a1", EARBUDS.asin, quantity=2),
            report_reply("done", "Cart: Voltix Buds Pro × 2", [EARBUDS.asin]),
        ],
    )

    await chat.send("Add two Voltix Buds Pro")

    assert await chat.interrupt_value() == {
        "actions": [
            {
                "action_id": "a1",
                "tool": "add_to_cart",
                "args": {"items": [{"asin": EARBUDS.asin, "quantity": 2}]},
                "description": "Add to cart: 2 × Voltix Buds Pro ($49.99 each)",
            }
        ]
    }
    assert len(chat.workers.sent) == 2
    assert chat.carts.add_calls == 0

    state = await chat.decide({"a1": {"approved": True, "comment": None}})

    chat.assert_script_used()
    assert len(chat.workers.sent) == 3  # the get_cart step's model call was not repeated
    assert chat.carts.add_calls == 1
    assert state["turn"].answer == "Added 2 Voltix Buds Pro."


async def test_cart_reserves_stock_only_after_the_shopper_approves() -> None:
    items = [{"asin": EARBUDS.asin, "quantity": 2}]
    chat = _chat(
        coordinator=[
            delegate_reply("cart", f"Reserve 2 of {EARBUDS.asin}"),
            AIMessage("Reserved 2 Voltix Buds Pro."),
        ],
        workers=[
            tool_call_reply(tool_call("reserve_items", "r1", items=items)),
            report_reply("done", "Reserved 2 Voltix Buds Pro at wh-east.", [EARBUDS.asin]),
        ],
    )
    await chat.carts.add(
        "user:alice", [LineItem(EARBUDS.asin, 2)], {EARBUDS.asin: Decimal("49.99")}
    )
    chat.carts.add_calls = 0

    await chat.send("Hold two Voltix Buds Pro for me")

    action = (await chat.interrupt_value())["actions"][0]
    assert (action["tool"], action["args"]) == ("reserve_items", {"items": items})
    assert chat.inventory.reservations == {}
    assert [(i.asin, i.quantity) for i in (await chat.carts.get("user:alice")).items] == [
        (EARBUDS.asin, 2)
    ]

    state = await chat.decide({"r1": {"approved": True}})

    chat.assert_script_used()
    [(_, held)] = chat.inventory.reservations.values()
    assert [(r.asin, r.quantity, r.warehouse_id) for r in held] == [(EARBUDS.asin, 2, "wh-east")]
    assert (await chat.carts.get("user:alice")).items == ()
    assert chat.carts.add_calls == 0
    assert state["turn"].answer == "Reserved 2 Voltix Buds Pro."


async def test_reserving_item_not_in_cart_skips_approval_and_reports_not_in_cart() -> None:
    items = [{"asin": EARBUDS.asin, "quantity": 1}]
    chat = _chat(
        coordinator=[
            delegate_reply("cart", f"Reserve 1 of {EARBUDS.asin}"),
            AIMessage("Add the Voltix Buds Pro to your cart first, then I can reserve it."),
        ],
        workers=[
            tool_call_reply(tool_call("reserve_items", "r1", items=items)),
            report_reply("needs_user_input", "Voltix Buds Pro must be in your cart first.", []),
        ],
    )

    state = await chat.send("Reserve the Voltix Buds Pro")

    chat.assert_script_used()
    assert chat.workers.sent[1][-1].content == (
        f"ERROR[not_in_cart]: {EARBUDS.asin}: requested 1, in cart 0"
    )
    assert chat.inventory.reservations == {}
    assert (
        state["turn"].answer == "Add the Voltix Buds Pro to your cart first, then I can reserve it."
    )


async def test_removing_one_item_while_approval_waits_still_resumes_and_reserves_the_other() -> (
    None
):
    chat = _chat(
        coordinator=[
            delegate_reply("cart", f"Reserve 1 of {EARBUDS.asin} and 1 of {HEADPHONES.asin}"),
            AIMessage("Reserved the headphones; earbuds were no longer in your cart."),
        ],
        workers=[
            tool_call_reply(
                tool_call("reserve_items", "r1", items=[{"asin": EARBUDS.asin, "quantity": 1}]),
                tool_call("reserve_items", "r2", items=[{"asin": HEADPHONES.asin, "quantity": 1}]),
            ),
            report_reply("done", "Reserved headphones; earbuds not in cart.", [HEADPHONES.asin]),
        ],
    )
    await chat.carts.add(
        "user:alice",
        [LineItem(EARBUDS.asin, 1), LineItem(HEADPHONES.asin, 1)],
        {EARBUDS.asin: Decimal("49.99"), HEADPHONES.asin: Decimal("129.00")},
    )

    await chat.send("Reserve both items in my cart")
    assert [a["action_id"] for a in (await chat.interrupt_value())["actions"]] == ["r1", "r2"]

    # Another thread empties the earbuds line before the shopper approves both actions.
    await chat.carts.remove("user:alice", EARBUDS.asin, None)
    state = await chat.decide({"r1": {"approved": True}, "r2": {"approved": True}})

    chat.assert_script_used()
    obs_r1, obs_r2 = chat.workers.sent[1][-2:]
    assert obs_r1.content == f"ERROR[not_in_cart]: {EARBUDS.asin}: requested 1, in cart 0"
    assert str(obs_r2.content).startswith(f"[{HEADPHONES.asin}] 1 reserved at wh-east until ")
    assert (await chat.carts.get("user:alice")).items == ()
    assert [r.asin for r in await chat.inventory.list_reservations("user:alice")] == [
        HEADPHONES.asin
    ]
    assert state["turn"].answer == "Reserved the headphones; earbuds were no longer in your cart."


async def test_rejection_comment_reaches_the_worker_and_nothing_runs() -> None:
    chat = _chat(
        coordinator=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("Not added.")],
        workers=[_add("a1", EARBUDS.asin), report_reply("failed", "The shopper declined.", [])],
    )
    await chat.send("Add the Voltix Buds Pro")

    await chat.decide({"a1": {"approved": False, "comment": "too pricey"}})

    observation = chat.workers.sent[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.content == "User rejected this action. Comment: too pricey"
    assert chat.carts.add_calls == 0


async def test_two_gated_calls_share_one_interrupt_with_mixed_decisions() -> None:
    both = tool_call_reply(
        tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}]),
        tool_call("add_to_cart", "a2", items=[{"asin": HEADPHONES.asin, "quantity": 1}]),
    )
    chat = _chat(
        coordinator=[delegate_reply("cart", "Add both"), AIMessage("Added the buds only.")],
        workers=[both, report_reply("done", "Cart: Voltix Buds Pro × 1", [EARBUDS.asin])],
    )
    await chat.send("Add both")

    actions = (await chat.interrupt_value())["actions"]
    await chat.decide({"a1": {"approved": True}, "a2": {"approved": False}})

    assert [a["action_id"] for a in actions] == ["a1", "a2"]
    assert chat.carts.lines["user:alice"] == {EARBUDS.asin: (1, Decimal("49.99"))}
    observations = {m.tool_call_id: m.content for m in chat.workers.sent[1][-2:]}
    assert observations["a1"].startswith(f"[{EARBUDS.asin}] Voltix Buds Pro × 1 @ $49.99")
    assert observations["a2"] == "User rejected this action. Comment: none"


async def test_a_report_sent_with_an_add_waits_for_the_approval_and_the_add() -> None:
    # The model reports "added" in the same step as the add itself, before anything ran.
    early = tool_call_reply(
        tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 2}]),
        tool_call(
            "WorkerResult",
            "r1",
            status="done",
            summary="Added 2 Voltix Buds Pro.",
            references=[EARBUDS.asin],
        ),
    )
    chat = _chat(
        coordinator=[
            delegate_reply("cart", f"Add 2 of {EARBUDS.asin}"),
            AIMessage("Added 2 Voltix Buds Pro."),
        ],
        workers=[early, report_reply("done", "Cart: Voltix Buds Pro × 2", [EARBUDS.asin])],
    )

    await chat.send("Add two Voltix Buds Pro")

    assert [a["action_id"] for a in (await chat.interrupt_value())["actions"]] == ["a1"]
    assert chat.carts.add_calls == 0

    state = await chat.decide({"a1": {"approved": True}})

    chat.assert_script_used()
    assert chat.carts.lines["user:alice"] == {EARBUDS.asin: (2, Decimal("49.99"))}
    added, too_early = chat.workers.sent[1][-2:]
    assert added.tool_call_id == "a1"
    assert added.content.startswith(f"[{EARBUDS.asin}] Voltix Buds Pro × 2 @ $49.99")
    assert too_early.tool_call_id == "r1"
    assert too_early.content.startswith("ERROR[report_too_early]: WorkerResult was sent")
    assert state["turn"].worker_results[0].result.summary == "Cart: Voltix Buds Pro × 2"


class _SlowEarbudsCart(FakeCartStore):
    """Adding the earbuds takes longer than adding anything else, as one write may."""

    async def add(
        self,
        user_id: str,
        items: Sequence[LineItem],
        unit_prices: Mapping[str, Decimal],
        *,
        idempotency_key: str | None = None,
    ) -> None:
        if items[0].asin == EARBUDS.asin:
            for _ in range(3):
                await asyncio.sleep(0)
        await super().add(user_id, items, unit_prices, idempotency_key=idempotency_key)


async def test_cart_changes_in_one_step_run_in_order_so_each_result_shows_the_earlier_ones() -> (
    None
):
    both = tool_call_reply(
        tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}]),
        tool_call("add_to_cart", "a2", items=[{"asin": HEADPHONES.asin, "quantity": 1}]),
    )
    chat = _chat(
        coordinator=[delegate_reply("cart", "Add both"), AIMessage("Added both.")],
        workers=[both, report_reply("done", "Cart: both", [EARBUDS.asin, HEADPHONES.asin])],
        carts=_SlowEarbudsCart([EARBUDS, HEADPHONES]),
    )
    await chat.send("Add both")

    await chat.decide({"a1": {"approved": True}, "a2": {"approved": True}})

    first, last = (str(m.content) for m in chat.workers.sent[1][-2:])
    assert "Voltix Over-Ear 700" not in first
    # Run together, the second add finished first and its result left the earbuds out; the
    # model then added them again.
    assert "Voltix Buds Pro × 1" in last
    assert "Voltix Over-Ear 700 × 1" in last


class _CancelledCart(FakeCartStore):
    """The first add is cancelled, as when the shopper disconnects or the turn times out."""

    async def add(
        self,
        user_id: str,
        items: Sequence[LineItem],
        unit_prices: Mapping[str, Decimal],
        *,
        idempotency_key: str | None = None,
    ) -> None:
        raise asyncio.CancelledError


async def test_a_cancelled_cart_change_leaves_no_later_call_unawaited() -> None:
    both = tool_call_reply(
        tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}]),
        tool_call("add_to_cart", "a2", items=[{"asin": HEADPHONES.asin, "quantity": 1}]),
    )
    chat = _chat(
        coordinator=[delegate_reply("cart", "Add both")],
        workers=[both],
        carts=_CancelledCart([EARBUDS, HEADPHONES]),
    )
    await chat.send("Add both")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            await chat.decide({"a1": {"approved": True}, "a2": {"approved": True}})
        except NodeCancelledError:  # how LangGraph reports a node that was cancelled
            pass
        else:
            pytest.fail("the cancellation should end the run")
        gc.collect()  # a coroutine nobody awaited warns when it's collected

    assert [str(w.message) for w in caught if "never awaited" in str(w.message)] == []


async def test_coordinator_step_cap_forces_an_answer_without_tools() -> None:
    delegations = [delegate_reply("qna", f"Attempt {i}") for i in range(5)]
    # The last step gets no tools, so a stray tool call in its reply is ignored.
    last = AIMessage("Here is what I found.", tool_calls=delegate_reply("qna", "more").tool_calls)
    chat = _chat(
        coordinator=[*delegations, last],
        workers=[report_reply("needs_user_input", "Which kind?", []) for _ in range(5)],
    )

    state = await chat.send("Something nice")

    chat.assert_script_used()
    assert chat.coordinator.bound_tools[:5] == [["Delegate"]] * 5
    assert chat.coordinator.bound_tools[5] == []
    assert state["turn"].answer == "Here is what I found."
    assert len(state["turn"].worker_results) == 5


async def test_token_budget_forces_an_answer_without_tools() -> None:
    expensive = delegate_reply("qna", "Find earbuds")
    expensive.usage_metadata = {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101}
    chat = _chat(
        coordinator=[expensive, AIMessage("Short answer.")],
        workers=[report_reply("done", "Buds", [])],
        settings=AgentSettings(turn_token_budget=100),
    )

    state = await chat.send("Earbuds?")

    assert chat.coordinator.bound_tools == [["Delegate"], []]
    assert state["turn"].tokens_used == 101
    assert state["turn"].answer == "Short answer."


async def test_only_the_first_of_two_delegations_runs() -> None:
    two = tool_call_reply(
        tool_call("Delegate", "d1", agent="qna", task="Find earbuds"),
        tool_call("Delegate", "d2", agent="cart", task="Show the cart"),
    )
    chat = _chat(
        coordinator=[two, AIMessage("Done.")],
        workers=[report_reply("done", "Buds", [])],
    )

    state = await chat.send("Earbuds, and my cart")

    chat.assert_script_used()
    assert [r.agent for r in state["turn"].worker_results] == ["qna"]


async def test_delegation_wins_over_text_in_the_same_reply() -> None:
    both = AIMessage(
        "Let me check that.", tool_calls=delegate_reply("qna", "Find earbuds").tool_calls
    )
    chat = _chat(
        coordinator=[both, AIMessage("The Voltix Buds Pro.")],
        workers=[report_reply("done", "Buds", [])],
    )

    state = await chat.send("Earbuds?")

    assert [r.agent for r in state["turn"].worker_results] == ["qna"]
    assert state["turn"].answer == "The Voltix Buds Pro."


async def test_every_model_failing_raises_llm_unavailable() -> None:
    failure = openai.APIConnectionError(request=httpx.Request("POST", "https://llm.invalid"))
    chat = _chat(coordinator=[failure])

    with pytest.raises(LLMUnavailableError):
        await chat.send("Earbuds?")


async def test_coordinator_safety_refusal_ends_with_polite_decline() -> None:
    refusal = AIMessage("", response_metadata={"finish_reason": "content_filter"})
    chat = _chat(coordinator=[refusal])

    state = await chat.send("Something unsafe")

    assert state["turn"].answer == REFUSAL_ANSWER
    assert state["turn"].worker_results == []


async def test_reused_tool_call_id_across_steps_still_runs_approved_call() -> None:
    chat = _chat(
        coordinator=[
            delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"),
            AIMessage("Added."),
        ],
        workers=[
            tool_call_reply(tool_call("get_cart", "same-id")),
            _add("same-id", EARBUDS.asin, quantity=1),
            report_reply("done", "Cart: Voltix Buds Pro × 1", [EARBUDS.asin]),
        ],
    )
    await chat.send("Add the buds")

    state = await chat.decide({"same-id": {"approved": True}})

    chat.assert_script_used()
    assert chat.carts.add_calls == 1
    assert state["turn"].answer == "Added."


async def test_history_trims_older_turns_but_keeps_latest_message_and_stored_state() -> None:
    chat = _chat(
        coordinator=[AIMessage("First answer."), AIMessage("Second answer.")],
        settings=AgentSettings(history_tokens=10),
    )
    await chat.send("First question")
    long_prompt = "x" * 200

    state = await chat.send(long_prompt)

    assert [m.content for m in chat.coordinator.sent[1][2:]] == [long_prompt]
    assert len(state["messages"]) == 4


async def test_whitespace_only_coordinator_reply_uses_fallback_answer() -> None:
    chat = _chat(coordinator=[AIMessage("   \n  ")])

    state = await chat.send("Hello")

    assert state["turn"].answer == FALLBACK_ANSWER


async def test_product_ids_in_the_answer_become_titles_in_the_turn_and_the_conversation() -> None:
    chat = _chat(
        coordinator=[
            AIMessage(
                f"{EARBUDS.asin} is in stock; the Voltix Over-Ear 700 ({HEADPHONES.asin}) too."
            ),
            AIMessage("You're welcome."),
        ]
    )

    state = await chat.send("Are they in stock?")
    await chat.send("Thanks")

    clean = "Voltix Buds Pro is in stock; the Voltix Over-Ear 700 too."
    assert state["turn"].answer == clean
    assert state["messages"][-1].content == clean
    # The next turn's coordinator reads the stored answer, not the one with IDs.
    assert [m.content for m in chat.coordinator.sent[1][2:]] == [
        "Are they in stock?",
        clean,
        "Thanks",
    ]


@pytest.mark.parametrize("call_id", [None, "", "  ", "a1"])
async def test_ambiguous_ids_abort_the_entire_step(call_id: str | None) -> None:
    second = tool_call("add_to_cart", "a2", items=[{"asin": HEADPHONES.asin, "quantity": 1}])
    second["id"] = call_id
    chat = _chat(
        [delegate_reply("cart", "Add both"), AIMessage("Could not add.")],
        [tool_call_reply(*_add("a1", EARBUDS.asin).tool_calls, second)],
    )

    state = await chat.send("Add both")

    assert not (await chat.graph.aget_state(chat.config)).interrupts
    assert state["turn"].worker_results[0].result.status == "failed"
    assert chat.carts.add_calls == 0
