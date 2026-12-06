"""Routing metrics: does the coordinator's first decision go to the right agent, or answer?"""

from collections import Counter
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import BaseModel, Field

from shopassist.agents.graph import ParentGraph
from shopassist.agents.state import AgentName, ParentState, TurnContext


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ExpectedRoute(BaseModel):
    action: Literal["delegate", "answer"]
    agent: AgentName | None = None  # set when action is "delegate"

    @property
    def label(self) -> str:
        return f"delegate:{self.agent}" if self.action == "delegate" else "answer"


class RoutingRow(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)  # the conversation, ending with the user
    # The products earlier turns showed ({asin: "title ($price)"}), as the graph would hold them.
    product_context: dict[str, str] = {}
    expected: ExpectedRoute
    # ASINs the coordinator's Delegate.task must carry when resolving product_context.
    expected_asins: list[str] = []


@dataclass(frozen=True, slots=True)
class RowResult:
    row: RoutingRow
    predicted: str  # a label such as "delegate:qna" or "answer"
    task: str | None = None  # Delegate.task when predicted is a delegation

    @property
    def correct(self) -> bool:
        return self.predicted == self.row.expected.label

    @property
    def asins_matched(self) -> bool | None:
        if not self.row.expected_asins:
            return None
        if not self.correct or self.task is None:
            return False
        unexpected = [
            asin for asin in self.row.product_context if asin not in self.row.expected_asins
        ]
        return all(asin in self.task for asin in self.row.expected_asins) and all(
            asin not in self.task for asin in unexpected
        )


def load_rows(path: Path, limit: int | None = None) -> list[RoutingRow]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [RoutingRow.model_validate_json(line) for line in lines if line.strip()]
    return rows[:limit]


async def first_decision(graph: ParentGraph, row: RoutingRow) -> tuple[str, str | None]:
    """Run the chat graph up to the coordinator's first decision and return `(label, task)`.

    The stream is closed right after that decision, so no worker runs and no services are needed.
    """
    history: list[AnyMessage] = [
        HumanMessage(m.content) if m.role == "user" else AIMessage(m.content) for m in row.messages
    ]
    state = ParentState(
        messages=history,
        product_context=row.product_context,
        turn=TurnContext(turn_id="routing-eval"),
    )
    stream = cast("AsyncGenerator[dict[str, Any]]", graph.astream(state, stream_mode="updates"))
    async with aclosing(stream):
        update = await anext(stream)
    turn: TurnContext = update["coordinator"]["turn"]
    if turn.pending:
        return f"delegate:{turn.pending.agent}", turn.pending.task
    return "answer", None


async def evaluate(rows: Sequence[RoutingRow], graph: ParentGraph) -> list[RowResult]:
    """Score each conversation on the production graph, one at a time."""
    return [RowResult(row, *(await first_decision(graph, row))) for row in rows]


def format_report(results: Sequence[RowResult]) -> str:
    """Accuracy, ASIN handoff accuracy, per-label P/R, confusion matrix, then every miss."""
    labels = sorted({r.row.expected.label for r in results} | {r.predicted for r in results})
    pairs = Counter((r.row.expected.label, r.predicted) for r in results)
    accuracy = sum(r.correct for r in results) / len(results)
    lines = [f"accuracy: {accuracy:.3f} ({len(results)} rows)"]
    handoffs = [r for r in results if r.asins_matched is not None]
    if handoffs:
        handoff_acc = sum(bool(r.asins_matched) for r in handoffs) / len(handoffs)
        lines.append(f"asin_handoff: {handoff_acc:.3f} ({len(handoffs)} rows)")
    lines += ["", "| label | precision | recall | rows |", "|---|---|---|---|"]
    for label in labels:
        predicted = sum(n for (_, got), n in pairs.items() if got == label)
        expected = sum(n for (want, _), n in pairs.items() if want == label)
        hits = pairs[(label, label)]
        precision = f"{hits / predicted:.3f}" if predicted else "-"
        recall = f"{hits / expected:.3f}" if expected else "-"
        lines.append(f"| {label} | {precision} | {recall} | {expected} |")
    lines += ["", "confusion (rows: expected, columns: predicted)", ""]
    lines += ["| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for want in labels:
        counts = " | ".join(str(pairs[(want, got)]) for got in labels)
        lines.append(f"| {want} | {counts} |")
    miss_lines = _format_misses(results)
    if miss_lines:
        lines += ["", "misses:", *miss_lines]
    return "\n".join(lines)


def _format_misses(results: Sequence[RowResult]) -> list[str]:
    lines: list[str] = []
    for r in results:
        prompt = r.row.messages[-1].content
        if not r.correct:
            lines.append(f"- {prompt}\n  expected {r.row.expected.label}, got {r.predicted}")
        elif r.asins_matched is False:
            lines.append(
                f"- {prompt}\n  expected ASINs {r.row.expected_asins} in task, got {r.task!r}"
            )
    return lines
