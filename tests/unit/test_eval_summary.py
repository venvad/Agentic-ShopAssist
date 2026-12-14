import argparse
from pathlib import Path

import pytest

from evals import cli
from evals.evaluators import generation, retrieval, routing, tool_calls
from evals.summary import (
    SuiteResult,
    check_gates,
    load_minimums,
    summarize,
    wilson_interval,
)
from shopassist.config import Settings


def test_only_selected_suites_are_gated() -> None:
    minimums = {"routing.accuracy": 0.9, "tool_calls.tool_accuracy": 0.9}

    result = SuiteResult(
        "routing", {"routing.accuracy": 0.85, "routing.asin_handoff": 0.5}, "report"
    )
    [gate] = check_gates([result], minimums)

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
    summary, success = summarize("smoke", results, {"routing.accuracy": 0.9})

    assert not success

    assert "**FAILED**: routing.accuracy" in summary
    assert "| routing.accuracy | 0.850 | 0.640-0.948 | 20 | 0.90 | FAIL |" in summary
    assert "| generation.faithfulness | 0.900 | - | - | - | - |" in summary
    assert "- routing: `routing-smoke-1`" in summary
    assert summary.endswith("## generation\n\ngeneration report\n")


def test_summary_table_shows_missing_gated_metrics() -> None:
    results = [SuiteResult("generation", {"generation.faithfulness": 0.9}, "report")]
    summary, success = summarize("smoke", results, {"generation.correctness": 0.8})

    assert not success
    assert "**UNGRADED**: generation.correctness" in summary
    assert "| generation.correctness | - | - | - | 0.80 | MISSING |" in summary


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


@pytest.mark.parametrize(
    ("name", "scores", "expected", "exit_code"),
    [
        ("generation", {"generation.correctness": 0.8}, "**passed**", 0),
        ("generation", {"generation.correctness": 0.5}, "**FAILED**: generation.correctness", 1),
        ("generation", {"generation.faithfulness": 1.0}, "**UNGRADED**: generation.correctness", 1),
        ("turns", {}, "**UNGRADED**: turns", 1),
        ("turns", {"turns.cart.duration_s_median": 3.0}, "**completed** (no gates)", 0),
    ],
)
async def test_cli_verdict_matches_the_saved_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    scores: dict[str, float],
    expected: str,
    exit_code: int,
) -> None:
    async def suite(settings: Settings, name: str, args: argparse.Namespace) -> SuiteResult:
        return SuiteResult(name, scores, "report")

    monkeypatch.setattr(cli, "_run_suite", suite)
    monkeypatch.setattr(cli, "SUMMARY", tmp_path / "out" / "summary.md")
    args = argparse.Namespace(suite="smoke", suite_filter=[name])

    code = await cli.run(Settings(_env_file=None), args)

    summary = cli.SUMMARY.read_text()
    assert code == exit_code
    assert expected in summary
    assert "routing.accuracy" not in summary
