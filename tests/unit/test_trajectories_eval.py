import json
from collections import Counter
from contextlib import nullcontext
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from evals.datasets import DATASET_FILES, SUITES, load_rows
from evals.evaluators.trajectories import (
    Attempt,
    Expected,
    FinalState,
    ScenarioResult,
    ScenarioRow,
    ToolCall,
    check,
    format_report,
    metric_rows,
    metrics,
    run_attempt,
    run_row,
    search_query_records,
)
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import ParentGraph, build_graph, checkpoint_serializer
from shopassist.config import AgentSettings
from tests.fakes.context import fake_context
from tests.fakes.llm import (
    ScriptedChatModel,
    delegate_reply,
    report_reply,
    tool_call,
    tool_call_reply,
)
from tests.fakes.ports import FakeCartStore, FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
ADD_EARBUDS = ScenarioRow(
    id="add-earbuds",
    kind="search_then_add",
    messages=["Find the Voltix Buds Pro and add them to my cart"],
    expected=Expected(
        cart={EARBUDS.asin: 1},
        required_tools=["search_products", "add_to_cart"],
        forbidden_tools=["reserve_items"],
        max_searches=1,
    ),
    rubric="Says the earbuds were added",
)


def _graph(coordinator: list[AIMessage], workers: list[AIMessage]) -> ParentGraph:
    gateway = {
        "router-fast": ScriptedChatModel(replies=list(coordinator)),
        "agent-default": ScriptedChatModel(replies=list(workers)),
    }
    return build_graph(gateway, AgentSettings(), InMemorySaver(serde=checkpoint_serializer()))


def _search_then_add_replies(times: int) -> tuple[list[AIMessage], list[AIMessage]]:
    coordinator = [
        delegate_reply("qna", "Find the Voltix Buds Pro"),
        delegate_reply("cart", f"Add 1 x {EARBUDS.asin}"),
        AIMessage("Added the Voltix Buds Pro to your cart."),
    ]
    workers = [
        tool_call_reply(tool_call("search_products", "s1", query="Voltix Buds Pro")),
        report_reply("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin]),
        tool_call_reply(
            tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}])
        ),
        report_reply("done", "Added", [EARBUDS.asin]),
    ]
    return coordinator * times, workers * times


class Shoppers:
    """A new cart per run, as the CLI gives each run a new shopper."""

    def __init__(self) -> None:
        self.carts: list[FakeCartStore] = []

    def new_context(self) -> RequestContext:
        self.carts.append(FakeCartStore([EARBUDS]))
        index, catalog = FakeIndex([EARBUDS.asin]), FakeCatalog([EARBUDS])
        return fake_context(index, catalog, self.carts[-1], thread_id=str(uuid4()))

    async def read_state(self, user_id: str) -> FinalState:
        lines = self.carts[-1].lines.get(user_id, {})
        return FinalState({asin: quantity for asin, (quantity, _) in lines.items()})


async def test_each_run_is_graded_on_its_cart_and_calls_and_the_rubric_judged_once() -> None:
    graph = _graph(*_search_then_add_replies(times=3))
    shoppers = Shoppers()
    judged: list[tuple[str, str, str]] = []

    async def rubric_check(conversation: str, reply: str, rubric: str) -> bool:
        judged.append((conversation, reply, rubric))
        return True

    result = await run_row(
        graph,
        lambda: nullcontext(shoppers.new_context()),
        shoppers.read_state,
        rubric_check,
        ADD_EARBUDS,
    )

    assert len(result.attempts) == 3
    assert result.passed_all
    first = result.attempts[0]
    assert first.cart == {EARBUDS.asin: 1}
    [(request, decision)] = first.approvals
    assert decision.approved
    assert request.actions[0].tool == "add_to_cart"
    names = [call.name for call in first.calls]
    assert names.count("Delegate") == 2  # the coordinator's calls are recorded too
    assert {"search_products", "add_to_cart"} <= set(names)
    assert first.search_queries == ["Voltix Buds Pro"]
    assert len(judged) == 1
    conversation, reply, rubric = judged[0]
    assert conversation.startswith("Shopper: Find the Voltix Buds Pro and add them to my cart")
    assert "Tool outputs:" in conversation
    assert "[search_products]" in conversation
    assert "[add_to_cart]" in conversation
    assert reply == "Added the Voltix Buds Pro to your cart."
    assert rubric == "Says the earbuds were added"
    assert result.rubric_passed is True


async def test_multiturn_rubric_context_includes_earlier_assistant_replies() -> None:
    coordinator = [
        delegate_reply("qna", "Find the Voltix Buds Pro"),
        AIMessage("I found the Voltix Buds Pro ($49.99)."),
        AIMessage("Yes, it costs $49.99."),
    ]
    workers = [
        tool_call_reply(tool_call("search_products", "s1", query="Voltix Buds Pro")),
        report_reply("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin]),
    ]
    row = ScenarioRow(
        id="follow",
        kind="product_question",
        messages=["Find the Voltix Buds Pro", "How much is it?"],
        expected=Expected(required_tools=["search_products"]),
        rubric="Gives the price $49.99",
    )
    shoppers = Shoppers()
    seen: list[str] = []

    async def rubric_check(conversation: str, reply: str, rubric: str) -> bool:
        seen.append(conversation)
        return True

    await run_row(
        _graph(coordinator, workers),
        lambda: nullcontext(shoppers.new_context()),
        shoppers.read_state,
        rubric_check,
        row,
        attempts=1,
    )

    assert "Assistant: I found the Voltix Buds Pro ($49.99)." in seen[0]
    assert seen[0].index("Assistant:") < seen[0].index("Shopper: How much is it?")
    assert "[search_products]" in seen[0]


async def test_a_refused_approval_leaves_the_cart_empty() -> None:
    coordinator, workers = _search_then_add_replies(times=1)
    coordinator[-1] = AIMessage("Okay, I didn't add them.")
    graph = _graph(coordinator, [*workers[:3], report_reply("done", "The shopper declined", [])])
    shoppers = Shoppers()
    row = ADD_EARBUDS.model_copy(
        update={"approve": False, "expected": Expected(cart={}), "rubric": None}
    )

    result = await run_row(
        graph,
        lambda: nullcontext(shoppers.new_context()),
        shoppers.read_state,
        _never_called,
        row,
        attempts=1,
    )

    assert result.attempts[0].cart == {}
    [(request, decision)] = result.attempts[0].approvals
    assert not decision.approved
    assert request.actions[0].action_id == "a1"
    assert result.passed_all
    # Refused, the call still counts as one the model made.
    assert "add_to_cart" in [call.name for call in result.attempts[0].calls]
    assert result.rubric_passed is None


def _has_denial(row: ScenarioRow) -> bool:
    return not row.approve if isinstance(row.approve, bool) else not all(row.approve)


@pytest.mark.parametrize(
    "row",
    [r for r in load_rows(ScenarioRow, DATASET_FILES["trajectories"]) if _has_denial(r)],
    ids=lambda r: r.id,
)
async def test_denial_needs_a_real_approval_on_each_turn(row: ScenarioRow) -> None:
    tool = row.expected.required_tools[0]
    expected_asin = next(iter(row.expected.cart or {}), EARBUDS.asin)
    product = make_product(expected_asin, "Test Product", "49.99")
    coordinator, workers = [], []
    for index, message in enumerate(row.messages):
        turn_approve = row.approve if isinstance(row.approve, bool) else row.approve[index]
        coordinator.extend([delegate_reply("cart", message), AIMessage("Done.")])
        if turn_approve:
            call = tool_call(
                "add_to_cart", f"a{index}", items=[{"asin": expected_asin, "quantity": 1}]
            )
            workers.extend([tool_call_reply(call), report_reply("done", "Added.", [expected_asin])])
        else:
            # In a two-denial case only the first call reaches approval; the last fails validation.
            qty = 21 if index == len(row.messages) - 1 else 1
            call = tool_call(tool, f"a{index}", items=[{"asin": expected_asin, "quantity": qty}])
            workers.extend([tool_call_reply(call), report_reply("failed", "Nothing changed.", [])])
    carts = FakeCartStore([product])
    context = fake_context(
        FakeIndex([expected_asin]), FakeCatalog([product]), carts, thread_id=str(uuid4())
    )

    async def read_state(user_id: str) -> FinalState:
        lines = carts.lines.get(user_id, {})
        return FinalState({asin: quantity for asin, (quantity, _) in lines.items()})

    attempt = await run_attempt(_graph(coordinator, workers), context, read_state, row)

    assert attempt.failures == (f"turn {len(row.messages)}: no denied {tool} approval",)


def test_approve_list_length_must_match_messages() -> None:
    with pytest.raises(ValueError, match="approve list must match"):
        ScenarioRow(
            id="bad", kind="denied", messages=["a", "b"], approve=[True], expected=Expected()
        )


async def _never_called(conversation: str, reply: str, rubric: str) -> bool:
    raise AssertionError


def test_check_names_every_broken_rule() -> None:
    expected = Expected(
        cart={"B1": 2},
        reserved={},
        required_tools=["get_cart"],
        forbidden_tools=["add_to_cart"],
        max_searches=1,
    )
    calls = [
        ToolCall("search_products", {"query": "a"}),
        ToolCall("search_products", {"query": "b"}),
        ToolCall("add_to_cart", {"items": [{"asin": "B1", "quantity": 1}]}),
    ]

    failures = check(expected, calls, FinalState(cart={"B1": 1}, reserved={"B1": 1}))

    assert failures == (
        "cart {'B1': 1}, expected {'B1': 2}",
        "reserved {'B1': 1}, expected {}",
        "never called get_cart",
        "called add_to_cart",
        "2 searches, at most 1 allowed",
    )
    assert check(Expected(), calls, FinalState(cart={"B1": 1})) == ()  # nothing to check


def _attempt(*failures: str, queries: tuple[str, ...] = ()) -> Attempt:
    calls = tuple(ToolCall("search_products", {"query": q}) for q in queries)
    return Attempt(calls, "reply", {}, {}, failures)


def _result(
    row_id: str, kind: str, *attempts: Attempt, rubric: bool | None = None
) -> ScenarioResult:
    row = ScenarioRow(id=row_id, kind=kind, messages=[f"message {row_id}"], expected=Expected())
    return ScenarioResult(row, attempts, rubric)


def test_pass_hat_3_needs_every_run_to_pass() -> None:
    results = [
        _result("a", "cart", _attempt(), _attempt(), _attempt(), rubric=True),
        _result("b", "cart", _attempt(), _attempt("called add_to_cart"), _attempt(), rubric=False),
        _result("c", "qna", _attempt(queries=("x", "y", "z")), _attempt(), _attempt()),
    ]

    assert metrics(results) == {"pass_rate": 8 / 9, "pass_hat_3": 2 / 3, "rubric_pass_rate": 0.5}
    assert metric_rows(results) == {"pass_hat_3": 3, "rubric_pass_rate": 2}
    report = format_report(results)
    assert "| cart | 2 | 0.833 | 0.500 | 0.095-0.905 | 0.500 |" in report
    assert "| qna | 1 | 1.000 | 1.000 | 0.207-1.000 | - |" in report
    assert "- b: message b\n  run 2: called add_to_cart" in report
    assert "at 3 (the cap) in 1 of 9 runs" in report
    assert search_query_records(results) == [
        {"scenario": "c", "attempt": 1, "query": q} for q in ("x", "y", "z")
    ]


def test_dataset_rows_are_valid_and_cover_every_kind() -> None:
    path = DATASET_FILES["trajectories"]
    rows = load_rows(ScenarioRow, path)
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    assert "trajectories" not in SUITES  # three full-app runs per scenario: named runs only
    assert len({row.id for row in rows}) == len(rows)
    assert all(count >= 2 for count in Counter(row.kind for row in rows).values())
    assert all(row.expected != Expected() for row in rows)  # every scenario checks something
    assert all("expected" in line for line in raw)
