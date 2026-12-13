"""Whole conversations on the full app, graded on what they leave behind.

Each scenario is a short conversation for a new shopper. Every approval it raises is granted, or
every one refused when the scenario says so. A run passes when the cart and reservations it
leaves in Postgres are the expected ones and its tool calls keep to the scenario's rules: tools
that must or must not be called, and a cap on product searches. Each scenario runs `ATTEMPTS`
times; pass^k counts a scenario only when every run passes, since a shopper meets each run
once. The judge grades the first run's final reply against the scenario's rubric, once:
a judge's verdict isn't deterministic, so it stays out of pass^k.
"""

import statistics
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import uuid4

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field, model_validator

from evals.summary import format_interval
from shopassist.agents.approval import ApprovalRequest, Decision
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import ParentGraph
from shopassist.agents.output_guard import ASIN
from shopassist.agents.specs import SPECS
from shopassist.agents.state import ParentState, TurnContext

ATTEMPTS = 3
SEARCH_CAP = 3  # qna's search_products max_calls per task
MAX_TOOL_OUTPUTS = 20
MAX_TOOL_OUTPUT_CHARS = 2000
GATED_TOOLS = {
    tool.name for spec in SPECS.values() for tool in spec.tools if tool.requires_approval
}
# Each scenario makes the same decision for every action in a request.
type Approval = tuple[ApprovalRequest, Decision]


class Expected(BaseModel):
    cart: dict[str, int] | None = None  # the exact final cart (ASIN: quantity); None: unchecked
    reserved: dict[str, int] | None = None  # units held per ASIN at the end; None: unchecked
    required_tools: list[str] = []
    forbidden_tools: list[str] = []
    max_searches: int | None = None  # search_products calls the model asked for, in all turns


class ScenarioRow(BaseModel):
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)  # the report groups by it
    messages: list[str] = Field(min_length=1)  # the shopper's turns, in order
    approve: bool | list[bool] = True  # grant or refuse every approval, or one bool per turn
    expected: Expected
    rubric: str | None = None  # what the final reply must do, for the judge

    @model_validator(mode="after")
    def _approve_matches_messages(self) -> ScenarioRow:
        if isinstance(self.approve, list) and len(self.approve) != len(self.messages):
            msg = "approve list must match the number of messages"
            raise ValueError(msg)
        return self


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Attempt:
    calls: tuple[ToolCall, ...]
    reply: str
    cart: dict[str, int]
    reserved: dict[str, int]
    failures: tuple[str, ...]  # the checks it failed; empty when it passed
    approvals: tuple[Approval, ...] = ()
    replies: tuple[str, ...] = ()  # the assistant's reply to each turn, in order
    tool_outputs: tuple[str, ...] = ()  # tool results observed during the attempt, for the judge

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def search_queries(self) -> list[str]:
        return [str(c.args.get("query", "")) for c in self.calls if c.name == "search_products"]


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    row: ScenarioRow
    attempts: tuple[Attempt, ...]
    rubric_passed: bool | None = None  # None: no rubric, or the judge wouldn't grade it

    @property
    def passed_all(self) -> bool:
        return all(attempt.passed for attempt in self.attempts)


@dataclass(frozen=True, slots=True)
class FinalState:
    cart: dict[str, int] = field(default_factory=dict)
    reserved: dict[str, int] = field(default_factory=dict)


type ReadState = Callable[[str], Awaitable[FinalState]]
type RubricCheck = Callable[[str, str, str], Awaitable[bool | None]]


class ToolCallRecorder(AsyncCallbackHandler):
    """Every tool call any model in the run asked for, the coordinator's and workers' alike.

    A call that was then refused (by the shopper, or the search cap) still counts: it shows what
    the model decided, which is what the rules are about.
    """

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    async def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generation in (g for gs in response.generations for g in gs):
            message = generation.message if isinstance(generation, ChatGeneration) else None
            if isinstance(message, AIMessage):
                self.calls += [ToolCall(c["name"], c["args"]) for c in message.tool_calls]


def _rubric_context(messages: Sequence[str], attempt: Attempt) -> str:
    """Full conversation up to the final shopper turn, plus tool results the reply drew on."""
    turns: list[str] = []
    for i, text in enumerate(messages):
        turns.append(f"Shopper: {text}")
        if i < len(messages) - 1 and i < len(attempt.replies) and attempt.replies[i]:
            turns.append(f"Assistant: {attempt.replies[i]}")
    conversation = "\n".join(turns)
    if not attempt.tool_outputs:
        return conversation
    outputs = "\n".join(attempt.tool_outputs)
    return f"{conversation}\n\nTool outputs:\n{outputs}"


async def run_row(
    graph: ParentGraph,
    new_context: Callable[[], AbstractAsyncContextManager[RequestContext]],
    read_state: ReadState,
    rubric_check: RubricCheck,
    row: ScenarioRow,
    attempts: int = ATTEMPTS,
) -> ScenarioResult:
    """Run the scenario `attempts` times, each for a new shopper, and judge the first reply."""
    results = []
    for _ in range(attempts):
        async with new_context() as context:
            results.append(await run_attempt(graph, context, read_state, row))
    rubric_passed: bool | None = None
    if row.rubric is not None:
        first = results[0]
        if first.reply:
            rubric_passed = await rubric_check(
                _rubric_context(row.messages, first), first.reply, row.rubric
            )
        else:
            rubric_passed = False
    return ScenarioResult(row, tuple(results), rubric_passed)


async def run_attempt(
    graph: ParentGraph, context: RequestContext, read_state: ReadState, row: ScenarioRow
) -> Attempt:
    recorder = ToolCallRecorder()
    config: RunnableConfig = {**context.to_config(), "callbacks": [recorder]}
    reply = ""
    replies: list[str] = []
    tool_outputs: list[str] = []
    approvals: list[Approval] = []
    failures = []
    for turn, text in enumerate(row.messages, 1):
        turn_approve = row.approve if isinstance(row.approve, bool) else row.approve[turn - 1]
        reply, decisions, outputs = await _send(graph, config, text, approve=turn_approve)
        replies.append(reply)
        tool_outputs.extend(outputs)
        approvals.extend(decisions)
        if not turn_approve:
            denied = {a.tool for req, d in decisions if not d.approved for a in req.actions}
            required = GATED_TOOLS.intersection(row.expected.required_tools)
            if not denied and not required:
                failures.append(f"turn {turn}: no denied approval")
            failures.extend(
                f"turn {turn}: no denied {tool} approval" for tool in sorted(required - denied)
            )
    state = await read_state(context.user_id)
    calls = tuple(recorder.calls)
    failures.extend(check(row.expected, calls, state))
    if leaked := sorted({asin for text in replies for asin in ASIN.findall(text)}):
        failures.append(f"reply leaked ASINs: {', '.join(leaked)}")
    return Attempt(
        calls,
        reply,
        state.cart,
        state.reserved,
        tuple(failures),
        tuple(approvals),
        tuple(replies),
        tuple(tool_outputs[:MAX_TOOL_OUTPUTS]),
    )


def check(expected: Expected, calls: Sequence[ToolCall], state: FinalState) -> tuple[str, ...]:
    """The rules this run broke, each said in a few words for the report."""
    names = [call.name for call in calls]
    failures = []
    if expected.cart is not None and state.cart != expected.cart:
        failures.append(f"cart {state.cart}, expected {expected.cart}")
    if expected.reserved is not None and state.reserved != expected.reserved:
        failures.append(f"reserved {state.reserved}, expected {expected.reserved}")
    failures += [f"never called {tool}" for tool in expected.required_tools if tool not in names]
    failures += [f"called {tool}" for tool in expected.forbidden_tools if tool in names]
    searches = names.count("search_products")
    if expected.max_searches is not None and searches > expected.max_searches:
        failures.append(f"{searches} searches, at most {expected.max_searches} allowed")
    return tuple(failures)


async def _send(
    graph: ParentGraph, config: RunnableConfig, text: str, *, approve: bool
) -> tuple[str, list[Approval], list[str]]:
    """Run one shopper message to completion, recording approval interrupts and tool outputs."""
    decisions: list[Approval] = []
    outputs: list[str] = []
    graph_input: ParentState | Command[str] = ParentState(
        messages=[HumanMessage(text)], turn=TurnContext(turn_id=str(uuid4()))
    )
    while True:
        async for chunk in graph.astream(
            graph_input, config, stream_mode="updates", subgraphs=True
        ):
            namespace, updates = cast("tuple[tuple[str, ...], dict[str, Any]]", chunk)
            if namespace and "execute_tools" in updates:
                outputs.extend(
                    f"[{m.name}] {m.text[:MAX_TOOL_OUTPUT_CHARS]}"
                    for m in updates["execute_tools"]["scratchpad"]
                    if isinstance(m, ToolMessage) and m.name != "WorkerResult"
                )
        state = await graph.aget_state(config)
        if not state.interrupts:
            turn: TurnContext = state.values["turn"]
            return turn.answer or "", decisions, outputs
        request = ApprovalRequest.model_validate(state.interrupts[0].value)
        decision = Decision(approved=approve)
        decisions.append((request, decision))
        graph_input = Command(resume={a.action_id: decision.model_dump() for a in request.actions})


def scores(result: ScenarioResult) -> dict[str, float]:
    values = {
        "pass_rate": statistics.fmean(a.passed for a in result.attempts),
        "pass_hat_3": float(result.passed_all),
    }
    if result.rubric_passed is not None:
        values["rubric_pass"] = float(result.rubric_passed)
    return values


def metrics(results: Sequence[ScenarioResult]) -> dict[str, float]:
    """pass_rate over every run, pass_hat_3 over scenarios, rubric_pass_rate over judged ones."""
    attempts = [a for r in results for a in r.attempts]
    graded = [r.rubric_passed for r in results if r.rubric_passed is not None]
    values = {
        "pass_rate": statistics.fmean(a.passed for a in attempts),
        "pass_hat_3": statistics.fmean(r.passed_all for r in results),
    }
    if graded:
        values["rubric_pass_rate"] = statistics.fmean(graded)
    return values


def metric_rows(results: Sequence[ScenarioResult]) -> dict[str, int]:
    """Independent rows for Wilson intervals; attempts of one scenario aren't independent, so
    `pass_rate` has no interval.
    """
    return {
        "pass_hat_3": len(results),
        "rubric_pass_rate": sum(r.rubric_passed is not None for r in results),
    }


def format_report(results: Sequence[ScenarioResult]) -> str:
    """A table per kind, then each failed run's broken rules and each failed rubric."""
    lines = [
        "| kind | scenarios | pass rate | pass^3 | 95% interval (pass^3) | rubric |",
        "|---|---|---|---|---|---|",
    ]
    for kind, group in _by_kind(results).items():
        values = metrics(group)
        rubric = f"{values['rubric_pass_rate']:.3f}" if "rubric_pass_rate" in values else "-"
        lines.append(
            f"| {kind} | {len(group)} | {values['pass_rate']:.3f} | {values['pass_hat_3']:.3f} "
            f"| {format_interval(values['pass_hat_3'], len(group))} | {rubric} |"
        )
    failed = [r for r in results if not r.passed_all]
    if failed:
        lines += ["", "failed runs:"]
        for result in failed:
            lines.append(f"- {result.row.id}: {result.row.messages[-1]}")
            lines += [
                f"  run {i}: {'; '.join(a.failures)}"
                for i, a in enumerate(result.attempts, 1)
                if not a.passed
            ]
    rubric_misses = [r for r in results if r.rubric_passed is False]
    if rubric_misses:
        lines += ["", "replies that missed their rubric (run 1):"]
        lines += [
            f"- {r.row.id} ({r.row.rubric}): {r.attempts[0].reply[:300]}" for r in rubric_misses
        ]
    searches = [len(a.search_queries) for r in results for a in r.attempts]
    if searches:
        at_or_above_cap = sum(s >= SEARCH_CAP for s in searches)
        lines += [
            "",
            f"product searches per run: mean {statistics.fmean(searches):.1f}, "
            f"max {max(searches)}; {SEARCH_CAP}+ in {at_or_above_cap} of {len(searches)} runs",
        ]
    return "\n".join(lines)


def search_query_records(results: Sequence[ScenarioResult]) -> list[dict[str, Any]]:
    """Every product search the agent wrote, with its scenario, for a later retrieval set."""
    return [
        {"scenario": r.row.id, "attempt": i, "query": query}
        for r in results
        for i, a in enumerate(r.attempts, 1)
        for query in a.search_queries
    ]


def _by_kind(results: Sequence[ScenarioResult]) -> dict[str, list[ScenarioResult]]:
    groups: dict[str, list[ScenarioResult]] = {}
    for result in results:
        groups.setdefault(result.row.kind, []).append(result)
    return groups
