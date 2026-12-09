"""Generation metrics: is the final answer faithful to the search results, and about the product
the shopper asked about?
"""

import statistics
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from evals.judge import Claim
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import ParentGraph
from shopassist.agents.state import ParentState, TurnContext

# The judge's check: (question, search results, answer) -> the answer's claims, marked supported.
type ClaimsCheck = Callable[[str, Sequence[str], str], Awaitable[list[Claim]]]


class GenerationRow(BaseModel):
    question: str = Field(min_length=1)
    # The products the question is about; the turn should show each of them as a product card.
    reference_asins: list[str] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class RowResult:
    row: GenerationRow
    answer: str  # empty when the turn ended without one (it stopped for an approval)
    references: list[str]  # the turn's product cards
    claims: list[Claim]

    @property
    def faithfulness(self) -> float | None:
        """The share of the answer's claims the search results support; None if it makes none."""
        if not self.claims:
            return None
        return sum(claim.supported for claim in self.claims) / len(self.claims)

    @property
    def reference_hit(self) -> bool:
        return all(asin in self.references for asin in self.row.reference_asins)


def load_rows(path: Path, limit: int | None = None) -> list[GenerationRow]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [GenerationRow.model_validate_json(line) for line in lines if line.strip()]
    return rows[:limit]


async def run_row(
    graph: ParentGraph,
    new_context: Callable[[], RequestContext],
    check_claims: ClaimsCheck,
    row: GenerationRow,
) -> RowResult:
    """Ask the question as the first turn of a new thread, then have the judge check the answer
    against the turn's raw search results (never the workers' summaries).
    """
    state = ParentState(
        messages=[HumanMessage(row.question)], turn=TurnContext(turn_id=str(uuid4()))
    )
    final = await graph.ainvoke(state, new_context().to_config())
    turn: TurnContext = final["turn"]
    answer = turn.answer or ""
    claims = await check_claims(row.question, turn.retrieved_contexts, answer) if answer else []
    return RowResult(row, answer, turn.references, claims)


def scores(result: RowResult) -> dict[str, float]:
    """The row's scores; an answer without factual claims has no faithfulness score."""
    row_scores = {"reference_hit": float(result.reference_hit)}
    if (faithfulness := result.faithfulness) is not None:
        row_scores["faithfulness"] = faithfulness
    return row_scores


def metrics(results: Sequence[RowResult]) -> dict[str, float]:
    values = {"reference_hit": statistics.fmean(r.reference_hit for r in results)}
    if scored := [f for r in results if (f := r.faithfulness) is not None]:
        values["faithfulness"] = statistics.fmean(scored)
    return values


def metric_rows(results: Sequence[RowResult]) -> dict[str, int]:
    """Rows behind the pass rates; faithfulness is a mean of fractions, so it has no entry."""
    return {"reference_hit": len(results)}


def format_report(results: Sequence[RowResult]) -> str:
    """The metrics, then every row that missed its product or made an unsupported claim."""
    values = metrics(results)
    with_claims = sum(r.faithfulness is not None for r in results)
    lines = [f"reference_hit: {values['reference_hit']:.3f} ({len(results)} rows)"]
    if "faithfulness" in values:
        lines.append(f"faithfulness: {values['faithfulness']:.3f} ({with_claims} rows with claims)")
    lines.append(f"rows without factual claims: {len(results) - with_claims}")
    misses = [r for r in results if not r.reference_hit]
    if misses:
        lines += ["", "product not shown:"]
        lines += [
            f"- {r.row.question}\n  expected {r.row.reference_asins}, shown {r.references}"
            for r in misses
        ]
    unsupported = [(r, c) for r in results for c in r.claims if not c.supported]
    if unsupported:
        lines += ["", "unsupported claims:"]
        lines += [f"- {r.row.question}\n  {c.claim}" for r, c in unsupported]
    return "\n".join(lines)
