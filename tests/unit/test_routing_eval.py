from pathlib import Path

from langchain_core.messages import AIMessage

from evals.evaluators.routing import (
    ChatMessage,
    ExpectedRoute,
    RoutingRow,
    RowResult,
    first_decision,
    format_report,
    load_rows,
)
from shopassist.agents.graph import build_graph
from shopassist.config import AgentSettings
from shopassist.llm.gateway import LLMGateway
from tests.fakes.llm import ScriptedChatModel, delegate_reply

DATASET = Path(__file__).resolve().parents[2] / "evals" / "datasets" / "routing.jsonl"


def _row(text: str, action: str, agent: str | None = None) -> RoutingRow:
    expected = ExpectedRoute.model_validate({"action": action, "agent": agent})
    return RoutingRow(messages=[ChatMessage(role="user", content=text)], expected=expected)


async def test_first_decision_reads_the_coordinators_choice_and_runs_nothing_else() -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("cart", "Show the cart"), AIMessage("Hi!")]
    )
    # An empty script fails the test if any worker runs.
    workers = ScriptedChatModel(replies=[])
    gateway = LLMGateway({"router-fast": coordinator, "agent-default": workers})
    graph = build_graph(gateway, AgentSettings(), None)
    follow_up = RoutingRow(
        messages=[
            ChatMessage(role="user", content="Find a charger"),
            ChatMessage(role="assistant", content="The Anker PowerCore costs $21.99."),
            ChatMessage(role="user", content="Add it to my cart"),
        ],
        product_context={"B0CHRG0001": "Anker PowerCore ($21.99)"},
        expected=ExpectedRoute(action="delegate", agent="cart"),
    )

    assert await first_decision(graph, follow_up) == "delegate:cart"
    assert await first_decision(graph, _row("Hi", "answer")) == "answer"
    sent = coordinator.sent[0]
    assert "B0CHRG0001: Anker PowerCore ($21.99)" in str(sent[1].content)
    assert [m.content for m in sent[2:]] == [m.content for m in follow_up.messages]


def test_report_has_accuracy_per_label_scores_confusion_and_misses() -> None:
    results = [
        RowResult(_row("earbuds?", "delegate", "qna"), "delegate:qna"),
        RowResult(_row("my cart", "delegate", "cart"), "delegate:qna"),
        RowResult(_row("hi", "answer"), "answer"),
        RowResult(_row("thanks", "answer"), "answer"),
    ]

    report = format_report(results)

    assert report.startswith("accuracy: 0.750 (4 rows)")
    assert "| delegate:qna | 0.500 | 1.000 | 1 |" in report
    assert "| delegate:cart | - | 0.000 | 1 |" in report
    assert "| delegate:cart | 0 | 0 | 1 |" in report  # expected cart, predicted qna
    assert "- my cart\n  expected delegate:cart, got delegate:qna" in report


def test_dataset_rows_load_and_end_with_the_shopper() -> None:
    rows = load_rows(DATASET)

    assert len(rows) >= 60
    assert all(row.messages[-1].role == "user" for row in rows)
    assert all((row.expected.agent is None) == (row.expected.action == "answer") for row in rows)
