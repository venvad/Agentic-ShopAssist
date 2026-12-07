import argparse
import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel

from evals import cli
from evals.experiments import run_rows
from evals.summary import SuiteResult, check_gates, format_summary, load_minimums
from shopassist.config import Settings


def test_only_metrics_this_run_measured_are_gated() -> None:
    minimums = {"routing.accuracy": 0.9, "tool_calls.tool_accuracy": 0.9}

    [gate] = check_gates({"routing.accuracy": 0.85, "routing.asin_handoff": 0.5}, minimums)

    assert (gate.metric, gate.passed) == ("routing.accuracy", False)


def test_summary_shows_the_verdict_each_metric_its_experiment_and_the_reports() -> None:
    results = [
        SuiteResult("routing", {"routing.accuracy": 0.85}, "routing report", "routing-smoke-1"),
        SuiteResult("generation", {"generation.faithfulness": 0.9}, "generation report"),
    ]
    gates = check_gates({"routing.accuracy": 0.85}, {"routing.accuracy": 0.9})

    summary = format_summary("smoke", results, gates)

    assert "**FAILED**: routing.accuracy" in summary
    assert "| routing.accuracy | 0.850 | 0.90 | FAIL |" in summary
    assert "| generation.faithfulness | 0.900 | - | - |" in summary
    assert "- routing: `routing-smoke-1`" in summary
    assert summary.endswith("## generation\n\ngeneration report\n")


def test_thresholds_file_names_metrics_the_suites_produce() -> None:
    minimums = load_minimums(cli.THRESHOLDS)

    assert all(0 < value <= 1 for value in minimums.values())
    assert {name.split(".")[0] for name in minimums} <= set(cli.SUITES)


def test_a_metric_below_its_minimum_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def regressed(settings: Settings, name: str, args: argparse.Namespace) -> SuiteResult:
        return SuiteResult(name, {"routing.accuracy": 0.5}, "report")

    monkeypatch.setattr(cli, "_run_suite", regressed)
    monkeypatch.setattr(cli, "SUMMARY", tmp_path / "out" / "summary.md")
    args = argparse.Namespace(suite="smoke", suite_filter=["routing"])

    exit_code = asyncio.run(cli.run(Settings(_env_file=None), args))

    assert exit_code == 1
    assert "**FAILED**: routing.accuracy" in (tmp_path / "out" / "summary.md").read_text()


class Row(BaseModel):
    n: int


async def test_rows_run_concurrently_and_come_back_in_order() -> None:
    async def double(row: Row) -> int:
        return row.n * 2

    results, experiment = await run_rows(
        [Row(n=i) for i in range(12)], double, lambda r: {"v": r}, None
    )

    assert (results, experiment) == ([i * 2 for i in range(12)], None)
