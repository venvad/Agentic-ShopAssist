from collections import Counter
from decimal import Decimal
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.messages.ai import UsageMetadata
from langgraph.checkpoint.memory import InMemorySaver

from evals.datasets import DATASET_FILES, load_rows
from evals.evaluators.retrieval import TimedReranker
from evals.evaluators.turns import TurnCost, TurnRow, format_report, metrics, run_row
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import ParentGraph, build_graph, checkpoint_serializer
from shopassist.config import AgentSettings
from shopassist.retrieval.rerank import NoopReranker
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
RERANK_USD = 0.0025


def _priced(message: AIMessage, usd: float) -> AIMessage:
    """The reply as LiteLLM reports it: its cost, and tokens of which 40 were cached."""
    message.response_metadata = {"response_cost": usd}
    message.usage_metadata = UsageMetadata(
        input_tokens=100,
        output_tokens=10,
        total_tokens=110,
        input_token_details={"cache_read": 40},
    )
    return message


def _graph(coordinator: list[AIMessage], workers: list[AIMessage]) -> ParentGraph:
    gateway = {
        "router-fast": ScriptedChatModel(replies=list(coordinator)),
        "agent-default": ScriptedChatModel(replies=list(workers)),
    }
    return build_graph(gateway, AgentSettings(), InMemorySaver(serde=checkpoint_serializer()))


async def test_only_the_last_message_is_measured_and_its_approval_is_granted() -> None:
    search = tool_call_reply(tool_call("search_products", "s1", query="earbuds"))
    add = tool_call_reply(
        tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}])
    )
    graph = _graph(
        coordinator=[
            _priced(delegate_reply("qna", "Find earbuds"), 1.0),  # setup turn
            _priced(AIMessage("The Voltix Buds Pro cost $49.99."), 1.0),
            _priced(delegate_reply("cart", f"Add 1 x {EARBUDS.asin}"), 0.001),  # measured
            _priced(AIMessage("Added them to your cart."), 0.001),
        ],
        workers=[
            _priced(search, 1.0),
            _priced(report_reply("done", "Voltix Buds Pro", [EARBUDS.asin]), 1.0),
            _priced(add, 0.001),
            _priced(report_reply("done", "Added", [EARBUDS.asin]), 0.001),
        ],
    )
    carts = FakeCartStore([EARBUDS])
    reranker = TimedReranker(NoopReranker())

    def new_context() -> RequestContext:
        index, catalog = FakeIndex([EARBUDS.asin]), FakeCatalog([EARBUDS])
        return fake_context(index, catalog, carts, thread_id=str(uuid4()), reranker=reranker)

    row = TurnRow(kind="add_after_search", messages=["Any earbuds?", "Add the first one."])
    result = await run_row(graph, new_context(), reranker, RERANK_USD, row)

    assert carts.lines["user:alice"] == {EARBUDS.asin: (1, Decimal("49.99"))}
    # Two coordinator and two worker calls; the approval resumed the worker without a new call.
    assert result.llm_calls == 4
    assert result.llm_usd == pytest.approx(0.004)
    assert (result.input_tokens, result.cached_tokens, result.output_tokens) == (400, 160, 40)
    # The setup turn's search was reranked; the measured turn named the product and didn't search.
    assert (len(reranker.latencies_ms), result.reranks, result.rerank_usd) == (1, 0, 0.0)


async def test_a_search_in_the_measured_turn_adds_its_rerank_cost() -> None:
    search = tool_call_reply(tool_call("search_products", "s1", query="earbuds"))
    graph = _graph(
        coordinator=[delegate_reply("qna", "Find earbuds"), AIMessage("Voltix Buds Pro.")],
        workers=[search, report_reply("done", "Voltix Buds Pro", [EARBUDS.asin])],
    )
    reranker = TimedReranker(NoopReranker())

    def new_context() -> RequestContext:
        index, catalog = FakeIndex([EARBUDS.asin]), FakeCatalog([EARBUDS])
        return fake_context(index, catalog, thread_id=str(uuid4()), reranker=reranker)

    row = TurnRow(kind="product_question", messages=["Any earbuds?"])
    result = await run_row(graph, new_context(), reranker, RERANK_USD, row)

    # Replies without a LiteLLM cost (as offline) count as calls that cost nothing.
    assert (result.llm_calls, result.llm_usd) == (4, 0.0)
    assert (result.reranks, result.total_usd) == (1, RERANK_USD)


def _cost(
    kind: str, llm_usd: float, reranks: int, duration_s: float, reply: str = "ok"
) -> TurnCost:
    row = TurnRow(kind=kind, messages=[f"a {kind} turn"])
    return TurnCost(
        row, llm_usd, 4, 1000, 250, 100, reranks, reranks * RERANK_USD, duration_s, reply
    )


def test_metrics_and_report_are_per_kind_of_turn() -> None:
    results = [
        _cost("product_question", 0.001, 1, 8.0),
        _cost("product_question", 0.002, 2, 10.0),
        _cost("cart_read", 0.0005, 0, 2.0),
        _cost("off_topic", 0.0005, 0, 1.0, reply=""),
    ]

    assert metrics(results) == pytest.approx(
        {
            "product_question.usd_per_1000_turns": 5.25,  # mean of 0.0035 and 0.007, x 1,000
            "product_question.duration_s_median": 9.0,
            "cart_read.usd_per_1000_turns": 0.5,
            "cart_read.duration_s_median": 2.0,
            "off_topic.usd_per_1000_turns": 0.5,
            "off_topic.duration_s_median": 1.0,
        }
    )
    report = format_report(results, [200.0, 300.0])
    product_row = "| product_question | 2 | 5.25 | 0.0070 | 29% | 4.0 | 1.5 | 1,000 | 25% | 100 |"
    assert product_row in report
    assert "| cart_read | 1 | 0.50 | 0.0005 | 100% | 4.0 | 0.0 |" in report
    assert "- cart_read: $0.0005 (4 LLM calls, 0 reranks), 2.0 s: a cart_read turn" in report
    assert (
        "- off_topic: $0.0005 (4 LLM calls, 0 reranks), 1.0 s [FAILED]: a off_topic turn" in report
    )
    assert "failed or fallback turns: 1 of 4" in report
    assert "p50 250 ms, p95 295 ms (2 calls)" in report


def test_dataset_covers_every_kind_with_at_least_two_rows() -> None:
    rows = load_rows(TurnRow, DATASET_FILES["turns"])

    kinds = Counter(row.kind for row in rows)
    assert min(kinds.values()) >= 2
    assert {"add_after_search", "remove", "reserve", "off_topic"} <= kinds.keys()
