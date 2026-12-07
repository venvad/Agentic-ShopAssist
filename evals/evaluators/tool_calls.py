"""Tool choice metrics: does a worker's first step call the right tool with the right arguments?"""

import json
import statistics
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import ToolCall
from pydantic import BaseModel, Field, JsonValue

from shopassist.agents.state import AgentName, WorkerState
from shopassist.agents.worker import WorkerGraph

METRICS = ("tool_accuracy", "argument_match")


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


def args_match(calls: Sequence[ToolCall], tool: str, expected: Mapping[str, JsonValue]) -> bool:
    """Whether the calls to `tool` contain every expected argument.

    A list argument may be split over parallel calls (two `search_reviews` calls with one ASIN
    each match `asins: [a, b]`), so lists are compared as sets across the calls. The arguments
    are the model's raw output, not yet validated, so a non-list value simply doesn't match.
    """
    calls_args = [call["args"] for call in calls if call["name"] == tool]
    for key, want in expected.items():
        got = [args[key] for args in calls_args if key in args]
        if isinstance(want, list):
            found = [item for value in got if isinstance(value, list) for item in value]
            if not all(item in found for item in want):
                return False
        elif want not in got:
            return False
    return bool(calls_args)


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


def format_report(results: Sequence[RowResult]) -> str:
    """A Markdown table with one row per agent, then every row that missed."""
    by_agent: dict[str, list[RowResult]] = {}
    for result in results:
        by_agent.setdefault(result.row.agent, []).append(result)
    lines = ["| agent | rows | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 2) + "|"]
    for agent, agent_results in by_agent.items():
        means = [statistics.fmean(r.scores[m] for r in agent_results) for m in METRICS]
        values = " | ".join(f"{v:.3f}" for v in means)
        lines.append(f"| {agent} | {len(agent_results)} | {values} |")
    misses = [r for r in results if r.scores["argument_match"] < 1]
    if misses:
        lines += ["", "misses:"]
        lines += [f"- {r.row.task}\n  expected {_expected(r.row)}, got {_got(r)}" for r in misses]
    return "\n".join(lines)


def _expected(row: ToolCallRow) -> str:
    return f"{row.expected_tool} {json.dumps(row.expected_args_subset)}"


def _got(result: RowResult) -> str:
    return "; ".join(f"{c['name']} {json.dumps(c['args'])}" for c in result.calls) or "no tool call"
