import pytest

from evals.cli import run_retrieval
from evals.evaluators.retrieval import RetrievalRow
from shopassist.config import Settings

pytestmark = pytest.mark.usefixtures("indexed_fixtures")


@pytest.mark.parametrize("collection_version", [None, 1])
async def test_retrieval_eval_scores_and_prints_each_search_mode(
    settings: Settings, collection_version: int | None
) -> None:
    rows = [
        RetrievalRow(query="PD-65 charger", relevant={"B0FIX00005": 3}),
        RetrievalRow(query="gigabit switch with 8 ports", relevant={"B0FIX00017": 3}),
    ]

    metrics, report = await run_retrieval(settings, rows, collection_version)

    assert {mode: m["recall_at_10"] for mode, m in metrics.items()} == {
        "dense": 1.0,
        "hybrid": 1.0,
        "hybrid_rerank": 1.0,
    }

    table = [line for line in report.splitlines() if line.startswith("| ")]
    assert [line.split(" | ")[0] for line in table] == [
        "| mode",
        "| dense",
        "| hybrid",
        "| hybrid_rerank",
    ]
    # Both queries name their product exactly, so every mode ranks it first.
    assert all(" | 1.000 | 1.000 | 0.200 | 1.000 | 1.000 |" in line for line in table[1:])
    expected_collection = f"products_v{collection_version}" if collection_version else "products"
    assert f"collection: {expected_collection}\n" in report
    assert '"calls": 2' in report
