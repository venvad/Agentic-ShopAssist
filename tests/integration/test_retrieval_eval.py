import pytest

from evals.cli import _evaluation, _shopper, run_retrieval
from evals.evaluators.retrieval import RetrievalRow
from shopassist.config import Settings
from shopassist.domain.models import LineItem
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.seed_inventory import seed_inventory
from shopassist.llm.gateway import offline_gateway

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


async def test_failed_evaluation_removes_only_its_own_writes(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evals.cli._gateway", lambda _: offline_gateway())
    async with _evaluation(settings) as (_, deps, pool, _):
        inventory = InventoryRepository(pool)
        await seed_inventory(CatalogRepository(pool), inventory)
        items = [LineItem("B0FIX00005", 1)]
        await deps.carts.add("user:other", items)
        stock = await inventory.get_availability([items[0].asin])

        async def fail_attempt() -> None:
            async with _shopper(pool, deps) as shopper:
                await deps.carts.add(shopper.user_id, items, idempotency_key="added")
                await deps.inventory.reserve(shopper.user_id, "held", items)
                raise RuntimeError

        with pytest.raises(RuntimeError):
            await fail_attempt()
        async with pool.connection() as conn:
            rows = await (await conn.execute("SELECT user_id FROM commerce.carts")).fetchall()
            assert rows == [{"user_id": "user:other"}]
        assert (await deps.carts.get("user:other")).items
        assert await inventory.get_availability([items[0].asin]) == stock
