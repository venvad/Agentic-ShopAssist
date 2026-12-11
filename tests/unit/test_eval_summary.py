import argparse
import asyncio
from pathlib import Path

import pytest

from evals import cli
from evals.evaluators import generation, retrieval, routing, tool_calls
from evals.summary import (
    SuiteResult,
    check_gates,
    format_summary,
    load_minimums,
    wilson_interval,
)
from shopassist.config import Settings


def test_only_metrics_this_run_measured_are_gated() -> None:
    minimums = {"routing.accuracy": 0.9, "tool_calls.tool_accuracy": 0.9}

    [gate] = check_gates({"routing.accuracy": 0.85, "routing.asin_handoff": 0.5}, minimums)

    assert (gate.metric, gate.passed) == ("routing.accuracy", False)


def test_summary_shows_the_verdict_each_metric_its_experiment_and_the_reports() -> None:
    results = [
        SuiteResult(
            "routing",
            {"routing.accuracy": 0.85},
            "routing report",
            "routing-smoke-1",
            rows={"routing.accuracy": 20},
        ),
        SuiteResult("generation", {"generation.faithfulness": 0.9}, "generation report"),
    ]
    gates = check_gates({"routing.accuracy": 0.85}, {"routing.accuracy": 0.9})

    summary = format_summary("smoke", results, gates)

    assert "**FAILED**: routing.accuracy" in summary
    assert "| routing.accuracy | 0.850 | 0.640-0.948 | 20 | 0.90 | FAIL |" in summary
    assert "| generation.faithfulness | 0.900 | - | - | - | - |" in summary
    assert "- routing: `routing-smoke-1`" in summary
    assert summary.endswith("## generation\n\ngeneration report\n")


def test_wilson_interval_matches_the_intervals_quoted_in_decisions() -> None:
    assert wilson_interval(58 / 60, 60) == pytest.approx((0.886, 0.991), abs=5e-4)
    assert wilson_interval(14 / 15, 15) == pytest.approx((0.702, 0.988), abs=5e-4)
    assert wilson_interval(1.0, 20) == pytest.approx((0.839, 1.0), abs=5e-4)
    assert wilson_interval(0.0, 0) == (0.0, 1.0)


def test_thresholds_file_names_metrics_the_suites_produce() -> None:
    minimums = load_minimums(cli.THRESHOLDS)
    produced = (
        {
            f"retrieval.{mode}.{m}"
            for mode in ("dense", "hybrid", "hybrid_rerank")
            for m in retrieval.METRICS
        }
        | {f"routing.{m}" for m in routing.metric_rows([])}
        | {f"tool_calls.{m}" for m in tool_calls.METRICS}
        | {f"generation.{m}" for m in generation.METRICS}
    )

    assert all(0 < value <= 1 for value in minimums.values())
    assert set(minimums) <= produced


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
