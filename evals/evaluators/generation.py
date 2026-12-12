"""Answer quality: is the final answer right, and faithful to what the search
found?

Each question follows up on products the shopper has just been shown, so it never has to name
them (naming gave the first set's answers away). Four slices test different ways to fail:
- fact: one detail from the listing;
- comparison: which of two similar products does something better;
- missing_spec: a detail neither the listing nor the reviews give, where the right answer is
  to say so, not to guess;
- mixed_reviews: an aspect buyers disagree on, where the answer must give both sides.

The judge grades two things: whether the answer does what the row's rubric says (correctness)
and which of its factual claims the search results support (faithfulness).
"""

import statistics
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from evals.judge import Claim
from evals.summary import format_interval
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import ParentGraph
from shopassist.agents.state import ParentState, TurnContext
from shopassist.domain.models import Product

type Slice = Literal["fact", "comparison", "missing_spec", "mixed_reviews"]
SLICES: tuple[Slice, ...] = ("fact", "comparison", "missing_spec", "mixed_reviews")
MAX_CONTEXTS = 20
MAX_CONTEXT_CHARS = 7000  # three full listings with headers
METRICS = ("correctness", "faithfulness")
SHOWN_OPENER = "Show me some options."  # the shopper's turn before the products were shown

# The judge's checks: (question, search results, answer) -> the answer's claims, marked
# supported; and (conversation, reply, rubric) -> whether the reply does what the rubric says.
type ClaimsCheck = Callable[[str, Sequence[str], str], Awaitable[list[Claim]]]
type RubricCheck = Callable[[str, str, str], Awaitable[bool | None]]


class GenerationRow(BaseModel):
    slice: Slice
    question: str = Field(min_length=1)
    context_asins: list[str] = Field(min_length=1)  # shown to the shopper before the question
    rubric: str = Field(min_length=1)  # what a right answer does, for the judge


@dataclass(frozen=True, slots=True)
class RowResult:
    row: GenerationRow
    shown: str  # the products as the shopper saw them, before the question
    answer: str  # empty when the turn ended without one (it stopped for an approval)
    contexts: list[str]  # the turn's raw search results, which the claims are checked against
    claims: list[Claim]
    rubric_passed: bool | None  # None: the judge wouldn't grade it

    @property
    def faithfulness(self) -> float | None:
        """The share of the answer's claims the search results support; None if it makes none."""
        if not self.claims:
            return None
        return sum(claim.supported for claim in self.claims) / len(self.claims)


def load_rows(path: Path, limit: int | None = None) -> list[GenerationRow]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [GenerationRow.model_validate_json(line) for line in lines if line.strip()]
    return rows[:limit]


def shown_label(product: Product) -> str:
    """`title ($price)`, the way the app lists a product it has shown."""
    price = f"${product.price:.2f}" if product.price is not None else "price unavailable"
    return f"{product.title} ({price})"


async def run_row(
    graph: ParentGraph,
    new_context: Callable[[], RequestContext],
    check_claims: ClaimsCheck,
    check_rubric: RubricCheck,
    row: GenerationRow,
) -> RowResult:
    """Ask the question on a new thread whose products were just shown, then have the judge
    check the answer against the row's rubric and the turn's raw search results (never the
    workers' summaries).
    """
    context = new_context()
    products = await context.catalog.get_many(row.context_asins)
    labels = {asin: shown_label(products[asin]) for asin in row.context_asins}
    shown = "\n".join(f"{i}. {label}" for i, label in enumerate(labels.values(), 1))
    messages: list[AnyMessage] = [
        HumanMessage(SHOWN_OPENER),
        AIMessage(f"Here's what I found:\n{shown}"),
        HumanMessage(row.question),
    ]
    state = ParentState(
        messages=messages, product_context=labels, turn=TurnContext(turn_id=str(uuid4()))
    )
    # Read each batch in model order, even when parallel searches finish out of order.
    contexts = [f"Products shown so far:\n{shown}"]
    answer = ""
    async for chunk in graph.astream(
        state, context.to_config(), stream_mode="updates", subgraphs=True
    ):
        namespace, updates = cast("tuple[tuple[str, ...], dict[str, Any]]", chunk)
        if not namespace and "output_guard" in updates:
            answer = updates["output_guard"]["turn"].answer
        if namespace and "execute_tools" in updates:
            contexts.extend(
                message.text[:MAX_CONTEXT_CHARS]
                for message in updates["execute_tools"]["scratchpad"]
                if isinstance(message, ToolMessage) and "evidence" in (message.artifact or {})
            )
    contexts = contexts[: 1 + MAX_CONTEXTS]
    claims = await check_claims(row.question, contexts, answer) if answer else []
    conversation = f"Shopper: {SHOWN_OPENER}\nAssistant: Here's what I found:\n{shown}\n"
    conversation += f"Shopper: {row.question}"
    rubric_passed = await check_rubric(conversation, answer, row.rubric) if answer else False
    return RowResult(row, shown, answer, contexts, claims, rubric_passed)


def scores(result: RowResult) -> dict[str, float]:
    """The row's scores; a score that doesn't apply to the row is left out."""
    row_scores: dict[str, float] = {}
    if result.rubric_passed is not None:
        row_scores["correctness"] = float(result.rubric_passed)
    if (faithfulness := result.faithfulness) is not None:
        row_scores["faithfulness"] = faithfulness
    return row_scores


def metrics(results: Sequence[RowResult]) -> dict[str, float]:
    values: dict[str, float] = {}
    for metric in METRICS:
        if scored := [s[metric] for s in map(scores, results) if metric in s]:
            values[metric] = statistics.fmean(scored)
    return values


def metric_rows(results: Sequence[RowResult]) -> dict[str, int]:
    """Rows behind the pass rates; faithfulness is a mean of fractions, so it has no entry."""
    return {"correctness": sum("correctness" in scores(r) for r in results)}


def format_report(results: Sequence[RowResult]) -> str:
    """A table per slice, then every wrong answer and unsupported claim."""
    lines = [
        "| slice | rows | correctness | 95% interval | faithfulness |",
        "|---|---|---|---|---|",
    ]
    for name in SLICES:
        group = [r for r in results if r.row.slice == name]
        if not group:
            continue
        values, counts = metrics(group), metric_rows(group)
        correctness = values.get("correctness")
        interval = "-"
        if correctness is not None:
            interval = format_interval(correctness, counts["correctness"])
        lines.append(
            f"| {name} | {len(group)} | {_value(correctness)} | {interval} "
            f"| {_value(values.get('faithfulness'))} |"
        )
    wrong = [r for r in results if r.rubric_passed is False]
    if wrong:
        lines += ["", "answers that missed their rubric:"]
        lines += [
            f"- [{r.row.slice}] {r.row.question}\n  rubric: {r.row.rubric}\n"
            f"  answer: {r.answer[:300] or '(none)'}"
            for r in wrong
        ]
    unsupported = [(r, c) for r in results for c in r.claims if not c.supported]
    if unsupported:
        lines += ["", "unsupported claims:"]
        lines += [f"- {r.row.question}\n  {c.claim}" for r, c in unsupported]
    return "\n".join(lines)


def verdict_records(results: Sequence[RowResult]) -> list[dict[str, Any]]:
    """Every judge verdict with what a person needs to check it: `calibrate-judge`'s input."""
    records: list[dict[str, Any]] = []
    for i, r in enumerate(results):
        base = {"row": i, "slice": r.row.slice, "question": r.row.question, "answer": r.answer}
        if r.rubric_passed is not None and r.answer:
            records.append(
                {
                    **base,
                    "id": f"rubric-{i}",
                    "kind": "rubric",
                    "shown": r.shown,
                    "rubric": r.row.rubric,
                    "judge": r.rubric_passed,
                }
            )
        records += [
            {
                **base,
                "id": f"claim-{i}-{j}",
                "kind": "claim",
                "claim": c.claim,
                "search_results": r.contexts,
                "judge": c.supported,
            }
            for j, c in enumerate(r.claims)
        ]
    return records


def _value(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"
