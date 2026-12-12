import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.datasets import DATASET_FILES, load_rows
from evals.evaluators.retrieval import (
    RetrievalRow,
    TimedReranker,
    evaluate,
    format_table,
    latency_summary,
    ndcg_at,
    precision_at,
    recall_at,
    reciprocal_rank,
)
from shopassist.retrieval.rerank import NoopReranker

RANKED = ["a", "x", "b", "y", "z", "c"]
RELEVANT = {"a": 3, "b": 2, "c": 1, "d": 1}


def test_recall_and_precision_count_relevant_results_in_the_top_k() -> None:
    assert recall_at(RANKED, RELEVANT, 5) == 2 / 4
    assert recall_at(RANKED, RELEVANT, 10) == 3 / 4
    assert precision_at(RANKED, RELEVANT, 5) == 2 / 5


def test_reciprocal_rank_uses_the_first_relevant_result() -> None:
    assert reciprocal_rank(["x", "y", "b"], RELEVANT) == 1 / 3
    assert reciprocal_rank(["x", "y"], RELEVANT) == 0.0


def test_ndcg_matches_a_hand_computed_value() -> None:
    dcg = 3 / math.log2(2) + 2 / math.log2(4) + 1 / math.log2(7)
    ideal = 3 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(5)

    assert ndcg_at(RANKED, RELEVANT, 10) == pytest.approx(dcg / ideal)
    assert ndcg_at(["a", "b", "c", "d"], RELEVANT, 10) == pytest.approx(1.0)
    # At 5, "c" in sixth place earns nothing.
    assert ndcg_at(RANKED, RELEVANT, 5) == pytest.approx((dcg - 1 / math.log2(7)) / ideal)


async def test_evaluate_averages_each_metric_over_the_rows() -> None:
    rows = [
        RetrievalRow(query="q1", relevant={"a": 3}),
        RetrievalRow(query="q2", relevant={"b": 3}),
    ]
    results = {"q1": ["a"], "q2": ["x", "b"]}

    async def search(query: str) -> list[str]:
        return results[query]

    metrics = await evaluate(rows, search)

    assert metrics["recall_at_10"] == 1.0
    assert metrics["mrr"] == (1 + 1 / 2) / 2
    assert set(await evaluate(rows, search, needs=True)) == {"precision_at_5", "ndcg_at_5"}
    assert metrics["precision_at_5"] == pytest.approx(0.2)


def test_load_rows_reads_jsonl_and_applies_the_limit(tmp_path: Path) -> None:
    path = tmp_path / "retrieval.jsonl"
    path.write_text(
        '{"query": "q1", "relevant": {"a": 3}}\n\n{"query": "q2", "relevant": {"b": 2}}\n',
        encoding="utf-8",
    )

    assert load_rows(RetrievalRow, path) == [
        RetrievalRow(query="q1", relevant={"a": 3}),
        RetrievalRow(query="q2", relevant={"b": 2}),
    ]
    assert len(load_rows(RetrievalRow, path, limit=1)) == 1


def test_format_table_has_a_row_per_mode() -> None:
    values = {"recall_at_5": 0.5, "recall_at_10": 0.75, "precision_at_5": 0.1, "ndcg_at_5": 0.2}
    table = format_table({"dense": values | {"mrr": 0.4, "ndcg_at_10": 0.3}})

    assert table.splitlines()[2] == "| dense | 0.500 | 0.750 | 0.100 | 0.200 | 0.400 | 0.300 |"


async def test_timed_reranker_records_every_call_that_has_documents() -> None:
    timed = TimedReranker(NoopReranker())

    assert await timed.rerank("q", ["a", "b"], 1) == [0]
    await timed.rerank("q", ["a"], 1)
    assert await timed.rerank("q", [], 1) == []  # Cohere is never called with no documents

    summary = latency_summary(timed.latencies_ms)
    assert summary["calls"] == 2
    assert 0 <= summary["p50"] <= summary["p95"] <= summary["p99"]


@pytest.mark.parametrize(
    "row",
    [
        {"query": "q", "relevant": {"a": 0}},
        {"query": "q", "relevant": {"a": 4}},
        {"query": "q", "relevant": {}},
        {"query": "", "relevant": {"a": 3}},
    ],
)
def test_retrieval_rows_reject_bad_grades_and_empty_fields(row: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RetrievalRow.model_validate(row)


def test_the_hand_labelled_set_loads_with_grades_of_1_or_2() -> None:
    rows = load_rows(RetrievalRow, DATASET_FILES["retrieval_needs"])

    assert len(rows) >= 30
    assert {grade for row in rows for grade in row.relevant.values()} == {1, 2}
