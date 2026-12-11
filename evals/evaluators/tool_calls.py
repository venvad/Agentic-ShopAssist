"""Tool choice metrics: does a worker's first step call the right tool with the right arguments?"""

import json
import statistics
from collections import Counter
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import ToolCall
from pydantic import BaseModel, Field, JsonValue, ValidationError

from evals.summary import format_interval
from shopassist.agents.specs import SPECS
from shopassist.agents.state import AgentName, WorkerResult, WorkerState
from shopassist.agents.worker import WorkerGraph

METRICS = ("tool_accuracy", "argument_match")
SCHEMAS = {
    tool.name: tool.tool.get_input_schema() for spec in SPECS.values() for tool in spec.tools
}
SCHEMAS["WorkerResult"] = WorkerResult
# Arguments a call may pass without the row expecting them: free text, and how many results
# to show. Any other argument a row doesn't list must be left out.
FREE_ARGS = {
    "search_products": {"query", "top_k"},
    "search_reviews": {"query", "top_k"},
    "WorkerResult": {"summary", "references"},
}


class ToolCallRow(BaseModel):
    agent: AgentName
    task: str = Field(min_length=1)
    expected_tool: str
    # Arguments the call must contain; free text such as a search query is left out.
    expected_args_subset: dict[str, JsonValue] = {}


@dataclass(frozen=True, slots=True)
class RowResult:
    row: ToolCallRow
    calls: list[ToolCall]
    scores: dict[str, float]


def load_rows(path: Path, limit: int | None = None) -> list[ToolCallRow]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [ToolCallRow.model_validate_json(line) for line in lines if line.strip()]
    return rows[:limit]


async def first_tool_calls(worker: WorkerGraph, task: str) -> list[ToolCall]:
    """Run the worker up to its first model reply and return the tool calls it asked for.

    The stream is closed right after that reply, so no tool runs and no catalog is needed.
    """
    stream = cast(
        "AsyncGenerator[dict[str, Any]]",
        worker.astream(WorkerState(task=task), stream_mode="updates"),
    )
    async with aclosing(stream):
        update = await anext(stream)
    return list(update["worker_llm"]["scratchpad"][-1].tool_calls)


def _valid_step(calls: Sequence[ToolCall], tool: str) -> bool:
    schema = SCHEMAS.get(tool)
    if schema is None or not issubclass(schema, BaseModel):
        return False
    if not calls or any(call["name"] != tool for call in calls):
        return False
    ids = [call["id"] for call in calls]
    if any(not key or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        return False
    if len(calls) > 1 and tool in {"remove_from_cart", "WorkerResult"}:
        return False
    try:
        for call in calls:
            schema.model_validate(call["args"], strict=True, extra="forbid")
    except ValidationError:
        return False
    return True


def args_match(calls: Sequence[ToolCall], tool: str, expected: Mapping[str, JsonValue]) -> bool:
    """Check the whole first step. Parallel calls may split a list across products."""
    if not _valid_step(calls, tool):
        return False
    calls_args = [call["args"] for call in calls]
    passed = {key for args in calls_args for key, value in args.items() if value is not None}
    if not passed <= expected.keys() | FREE_ARGS.get(tool, set()):
        return False
    for key, want in expected.items():
        got = [args.get(key) for args in calls_args]
        if isinstance(want, list):
            found = [item for value in got if isinstance(value, list) for item in value]
            if not _same_items(found, want):
                return False
        elif any(value != want for value in got):
            return False
    return True


def _same_items(found: Sequence[JsonValue], want: Sequence[JsonValue]) -> bool:
    found_keys = Counter(json.dumps(item, sort_keys=True) for item in found)
    want_keys = Counter(json.dumps(item, sort_keys=True) for item in want)
    if any(isinstance(item, dict) for item in want):
        return found_keys == want_keys
    return found_keys.keys() == want_keys.keys()


def score_row(calls: Sequence[ToolCall], row: ToolCallRow) -> dict[str, float]:
    right_tool = bool(calls) and calls[0]["name"] == row.expected_tool
    right_args = right_tool and args_match(calls, row.expected_tool, row.expected_args_subset)
    return {"tool_accuracy": float(right_tool), "argument_match": float(right_args)}


async def run_row(workers: Mapping[AgentName, WorkerGraph], row: ToolCallRow) -> RowResult:
    """Score the row's task on its agent's worker."""
    calls = await first_tool_calls(workers[row.agent], row.task)
    return RowResult(row, calls, score_row(calls, row))


def scores(result: RowResult) -> dict[str, float]:
    return result.scores


def metrics(results: Sequence[RowResult]) -> dict[str, float]:
    """Each metric's mean over every agent's rows."""
    return {metric: statistics.fmean(r.scores[metric] for r in results) for metric in METRICS}


def metric_rows(results: Sequence[RowResult]) -> dict[str, int]:
    """How many rows each metric averages over (every metric is a pass rate)."""
    return dict.fromkeys(METRICS, len(results))


def format_report(results: Sequence[RowResult]) -> str:
    """A Markdown table with one row per agent, then every row that missed."""
    by_agent: dict[str, list[RowResult]] = {}
    for result in results:
        by_agent.setdefault(result.row.agent, []).append(result)
    header = " | ".join(METRICS)
    lines = [f"| agent | rows | {header} | argument_match 95% |", "|---" * (len(METRICS) + 3) + "|"]
    for agent, agent_results in by_agent.items():
        means = [statistics.fmean(r.scores[m] for r in agent_results) for m in METRICS]
        values = " | ".join(f"{v:.3f}" for v in means)
        interval = format_interval(means[-1], len(agent_results))
        lines.append(f"| {agent} | {len(agent_results)} | {values} | {interval} |")
    misses = [r for r in results if r.scores["argument_match"] < 1]
    if misses:
        lines += ["", "misses:"]
        lines += [f"- {r.row.task}\n  expected {_expected(r.row)}, got {_got(r)}" for r in misses]
    return "\n".join(lines)


def _expected(row: ToolCallRow) -> str:
    return f"{row.expected_tool} {json.dumps(row.expected_args_subset)}"


def _got(result: RowResult) -> str:
    return "; ".join(f"{c['name']} {json.dumps(c['args'])}" for c in result.calls) or "no tool call"
