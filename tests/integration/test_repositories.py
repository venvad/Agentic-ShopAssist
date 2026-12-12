from dataclasses import replace
from decimal import Decimal

from shopassist.domain.models import Product, StockLevel
from shopassist.infra.db import Pool
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.seed_inventory import WAREHOUSES, on_hand, seed_inventory


def _product(asin: str, price: Decimal | None = Decimal("10.00"), title: str = "Widget") -> Product:
    return Product(
        asin=asin,
        title=title,
        features=("one", "two"),
        description="desc",
        category="Computers",
        price=price,
        image_url="https://example.com/a.jpg",
        avg_rating=4.5,
        rating_count=10,
    )


async def test_upsert_inserts_then_skips_unchanged_rows(pool: Pool) -> None:
    catalog = CatalogRepository(pool)
    products = [_product("B0TEST0001"), _product("B0TEST0002", price=None)]

    assert await catalog.upsert_many(products) == 2
    assert await catalog.upsert_many(products) == 0


async def test_metadata_changes_reach_the_catalog_without_a_price_or_text_change(
    pool: Pool,
) -> None:
    catalog = CatalogRepository(pool)
    original = _product("B0TEST0001")
    await catalog.upsert_many([original])
    updated = replace(original, rating_count=11, avg_rating=4.75, image_url=None, category="Audio")

    await catalog.upsert_many([updated])

    assert (await catalog.get_many([updated.asin]))[updated.asin] == updated


async def test_upsert_updates_rows_whose_content_changed(pool: Pool) -> None:
    catalog = CatalogRepository(pool)
    original = _product("B0TEST0001")
    await catalog.upsert_many([original])
    changed = replace(original, title="Widget 2")

    assert await catalog.upsert_many([changed, _product("B0TEST0002")]) == 2
    assert (await catalog.get_many(["B0TEST0001"]))["B0TEST0001"].title == "Widget 2"


async def test_get_many_round_trips_and_keeps_requested_order(pool: Pool) -> None:
    catalog = CatalogRepository(pool)
    stored = [_product("B0TEST0001"), _product("B0TEST0002", price=None)]
    await catalog.upsert_many(stored)

    found = await catalog.get_many(["B0TEST0002", "B0MISSING0", "B0TEST0001"])

    assert list(found) == ["B0TEST0002", "B0TEST0001"]
    assert found["B0TEST0001"] == stored[0]
    assert found["B0TEST0002"].price is None


async def test_list_asins_is_sorted(pool: Pool) -> None:
    catalog = CatalogRepository(pool)
    await catalog.upsert_many([_product("B0TEST0002"), _product("B0TEST0001")])

    assert await catalog.list_asins() == ["B0TEST0001", "B0TEST0002"]


async def test_seed_inventory_is_deterministic_and_idempotent(pool: Pool) -> None:
    catalog = CatalogRepository(pool)
    inventory = InventoryRepository(pool)
    await catalog.upsert_many([_product("B0TEST0001"), _product("B0TEST0002")])

    assert await seed_inventory(catalog, inventory) == 2 * len(WAREHOUSES)
    assert await seed_inventory(catalog, inventory) == 0

    async with pool.connection() as conn:
        rows = await (
            await conn.execute("SELECT warehouse_id, asin, on_hand FROM inventory.stock")
        ).fetchall()
    assert len(rows) == 6
    assert all(row["on_hand"] == on_hand(row["asin"], row["warehouse_id"]) for row in rows)


async def test_seed_inventory_skips_unpriced_products(pool: Pool) -> None:
    catalog = CatalogRepository(pool)
    inventory = InventoryRepository(pool)
    await catalog.upsert_many([_product("B0PRICED01"), _product("B0NOPRICE1", price=None)])

    assert await seed_inventory(catalog, inventory) == len(WAREHOUSES)
    assert await inventory.get_availability(["B0PRICED01", "B0NOPRICE1"]) == {
        "B0PRICED01": {w.id: on_hand("B0PRICED01", w.id) for w in WAREHOUSES}
    }


async def test_reseeding_keeps_existing_stock(pool: Pool) -> None:
    catalog = CatalogRepository(pool)
    inventory = InventoryRepository(pool)
    await catalog.upsert_many([_product("B0TEST0001")])
    await inventory.seed(WAREHOUSES, [StockLevel("wh-east", "B0TEST0001", 99)])

    await seed_inventory(catalog, inventory)

    async with pool.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT on_hand FROM inventory.stock "
                "WHERE warehouse_id = 'wh-east' AND asin = 'B0TEST0001'"
            )
        ).fetchone()
    assert row == {"on_hand": 99}


async def test_empty_batches_write_nothing(pool: Pool) -> None:
    assert await CatalogRepository(pool).upsert_many([]) == 0
    assert await InventoryRepository(pool).seed(WAREHOUSES, []) == 0
