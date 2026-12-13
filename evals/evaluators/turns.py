"""Cost and latency per turn, by kind of turn (spec M9).

Each row is a short conversation on a new thread for a new shopper. The earlier messages set the
scene (a search, a cart add) and aren't measured; the last one is. Every approval is granted at
once, so a gated turn is measured through its resume and none of its time is a shopper's.
"""

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field

from evals.evaluators.retrieval import TimedReranker, latency_summary
from shopassist.agents.approval import ApprovalRequest, Decision
from shopassist.agents.context import RequestContext
from shopassist.agents.coordinator import FALLBACK_ANSWER
from shopassist.agents.graph import ParentGraph
from shopassist.agents.state import ParentState, TurnContext


class TurnRow(BaseModel):
    kind: str = Field(min_length=1)  # e.g. "add_after_search"; the report groups by it
    messages: list[str] = Field(min_length=1)  # one conversation; only the last is measured


@dataclass(frozen=True, slots=True)
class TurnCost:
    row: TurnRow
    llm_usd: float
    llm_calls: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reranks: int
    rerank_usd: float
    duration_s: float
    reply: str = ""

    @property
    def total_usd(self) -> float:
        return self.llm_usd + self.rerank_usd

    @property
    def failed(self) -> bool:
        """True when the measured turn returned no answer or the coordinator fallback."""
        return not self.reply.strip() or self.reply == FALLBACK_ANSWER


class LLMUsage(AsyncCallbackHandler):
    """Adds up the cost and tokens of every model reply in a run, its subgraphs' included.

    The cost is LiteLLM's own figure for each response (`response_cost`), priced from the model
    that actually answered, so a fallback to Claude is priced as Claude.
    """

    def __init__(self) -> None:
        self.usd = 0.0
        self.calls = 0
        self.input_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0

    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generation in (g for gs in response.generations for g in gs):
            if not isinstance(generation, ChatGeneration):
                continue
            message = generation.message
            self.calls += 1
            self.usd += message.response_metadata.get("response_cost") or 0.0
            if usage := getattr(message, "usage_metadata", None):
                self.input_tokens += usage["input_tokens"]
                self.output_tokens += usage["output_tokens"]
                self.cached_tokens += usage.get("input_token_details", {}).get("cache_read", 0)


async def run_row(
    graph: ParentGraph,
    context: RequestContext,
    reranker: TimedReranker,
    rerank_usd_per_call: float,
    row: TurnRow,
) -> TurnCost:
    """Send the row's messages on one new thread and measure the last one.

    Rows must run one at a time: reranks are counted on the reranker all turns share.
    """
    config = context.to_config()
    *setup, measured = row.messages
    for text in setup:
        await _send(graph, config, text)
    usage = LLMUsage()
    reranks_before = len(reranker.latencies_ms)
    started = time.perf_counter()
    reply = await _send(graph, {**config, "callbacks": [usage]}, measured)
    duration_s = time.perf_counter() - started
    reranks = len(reranker.latencies_ms) - reranks_before
    return TurnCost(
        row=row,
        llm_usd=usage.usd,
        llm_calls=usage.calls,
        input_tokens=usage.input_tokens,
        cached_tokens=usage.cached_tokens,
        output_tokens=usage.output_tokens,
        reranks=reranks,
        rerank_usd=reranks * rerank_usd_per_call,
        duration_s=duration_s,
        reply=reply,
    )


async def _send(graph: ParentGraph, config: RunnableConfig, text: str) -> str:
    """One shopper message, run to the end of its turn, approving every action it proposes."""
    graph_input: ParentState | Command[str] = ParentState(
        messages=[HumanMessage(text)], turn=TurnContext(turn_id=str(uuid4()))
    )
    while True:
        await graph.ainvoke(graph_input, config)
        state = await graph.aget_state(config)
        if not state.interrupts:
            turn: TurnContext = state.values["turn"]
            return turn.answer or ""
        request = ApprovalRequest.model_validate(state.interrupts[0].value)
        approved = Decision(approved=True).model_dump()
        graph_input = Command(resume={action.action_id: approved for action in request.actions})


def scores(result: TurnCost) -> dict[str, float]:
    return {
        "cost_usd": result.total_usd,
        "llm_calls": float(result.llm_calls),
        "reranks": float(result.reranks),
        "duration_s": result.duration_s,
    }


def metrics(results: Sequence[TurnCost]) -> dict[str, float]:
    """Per kind: the mean cost of 1,000 such turns, and the median turn time.

    There's no figure across kinds: weighting them would need a traffic mix nobody has measured.
    """
    values: dict[str, float] = {}
    for kind, group in _by_kind(results).items():
        values[f"{kind}.usd_per_1000_turns"] = 1000 * statistics.fmean(r.total_usd for r in group)
        values[f"{kind}.duration_s_median"] = statistics.median(r.duration_s for r in group)
    return values


def format_report(results: Sequence[TurnCost], rerank_latencies_ms: Sequence[float]) -> str:
    """A table per kind of turn, every row's own figures, and the live rerank latency."""
    lines = [
        "| kind | turns | $ per 1,000 turns | max $ per turn | LLM share | LLM calls | reranks "
        "| input tokens | cached | output tokens | median s | max s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for kind, group in _by_kind(results).items():
        cost = sum(r.total_usd for r in group)
        input_tokens = sum(r.input_tokens for r in group)
        lines.append(
            f"| {kind} | {len(group)} "
            f"| {1000 * cost / len(group):.2f} "
            f"| {max(r.total_usd for r in group):.4f} "
            f"| {_share(sum(r.llm_usd for r in group), cost)} "
            f"| {statistics.fmean(r.llm_calls for r in group):.1f} "
            f"| {statistics.fmean(r.reranks for r in group):.1f} "
            f"| {input_tokens / len(group):,.0f} "
            f"| {_share(sum(r.cached_tokens for r in group), input_tokens)} "
            f"| {statistics.fmean(r.output_tokens for r in group):,.0f} "
            f"| {statistics.median(r.duration_s for r in group):.1f} "
            f"| {max(r.duration_s for r in group):.1f} |"
        )
    lines += ["", "turns (the measured message):"]
    lines += [
        f"- {r.row.kind}: ${r.total_usd:.4f} ({r.llm_calls} LLM calls, {r.reranks} reranks), "
        f"{r.duration_s:.1f} s{' [FAILED]' if r.failed else ''}: {r.row.messages[-1]}"
        for r in results
    ]
    failed = [r for r in results if r.failed]
    if failed:
        lines += ["", f"failed or fallback turns: {len(failed)} of {len(results)}"]
    if len(rerank_latencies_ms) > 1:  # percentiles need two calls
        latency = latency_summary(rerank_latencies_ms)
        lines += [
            "",
            f"rerank latency, every call including setup turns: p50 {latency['p50']:.0f} ms, "
            f"p95 {latency['p95']:.0f} ms ({len(rerank_latencies_ms)} calls)",
        ]
    return "\n".join(lines)


def _by_kind(results: Sequence[TurnCost]) -> dict[str, list[TurnCost]]:
    groups: dict[str, list[TurnCost]] = {}
    for result in results:
        groups.setdefault(result.row.kind, []).append(result)
    return groups


def _share(part: float, whole: float) -> str:
    return f"{part / whole:.0%}" if whole else "-"
