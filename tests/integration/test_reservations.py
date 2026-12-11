"""Reservations against real Postgres: all-or-nothing, idempotent, and safe under concurrency."""

import asyncio
from datetime import timedelta

import pytest

from shopassist.domain.errors import Conflict, InsufficientStock
from shopassist.domain.models import LineItem, Reservation, StockLevel
from shopassist.domain.ports import InventoryStore
from shopassist.infra.db import Pool
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.seed_inventory import WAREHOUSES
from shopassist.services.inventory_service import RESERVATION_TTL, InventoryService, allocate
from tests.fakes.ports import FakeInventoryStore, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
HEADPHONES = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")
ALICE = "user:alice"


@pytest.fixture
async def inventory(pool: Pool) -> InventoryService:
    """5 earbuds (3 in wh-east, 2 in wh-west) and 1 pair of headphones."""
    await CatalogRepository(pool).upsert_many([EARBUDS, HEADPHONES])
    stock = [
        StockLevel("wh-east", EARBUDS.asin, 3),
        StockLevel("wh-west", EARBUDS.asin, 2),
        StockLevel("wh-east", HEADPHONES.asin, 1),
    ]
    await InventoryRepository(pool).seed(WAREHOUSES, stock)
    return InventoryService(InventoryRepository(pool))


async def _rows_for_key(pool: Pool, key: str) -> int:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT count(*) AS n FROM inventory.reservations WHERE idempotency_key = %s", (key,)
        )
        row = await cursor.fetchone()
    assert row is not None
    return int(row["n"])


def _split(reservations: list[Reservation]) -> list[tuple[str, str, int]]:
    return [(r.warehouse_id, r.asin, r.quantity) for r in reservations]


async def test_reservation_splits_across_warehouses_and_lowers_availability(
    inventory: InventoryService,
) -> None:
    reservations = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 4)])

    assert _split(reservations) == [
        ("wh-east", EARBUDS.asin, 3),
        ("wh-west", EARBUDS.asin, 1),
    ]
    assert await inventory.check_availability([EARBUDS.asin]) == {
        EARBUDS.asin: {"wh-east": 0, "wh-west": 1}
    }


async def test_one_unfillable_line_reserves_nothing(
    inventory: InventoryService, pool: Pool
) -> None:
    lines = [LineItem(EARBUDS.asin, 1), LineItem(HEADPHONES.asin, 2)]

    with pytest.raises(InsufficientStock):
        await inventory.reserve(ALICE, "t:c1", lines)

    assert await _rows_for_key(pool, "t:c1") == 0
    assert sum((await inventory.check_availability([EARBUDS.asin]))[EARBUDS.asin].values()) == 5


async def test_20_concurrent_reservations_for_5_units_reserve_exactly_5(
    inventory: InventoryService,
) -> None:
    attempts = [
        inventory.reserve(f"user:{i}", f"t{i}:c1", [LineItem(EARBUDS.asin, 1)]) for i in range(20)
    ]

    outcomes = await asyncio.gather(*attempts, return_exceptions=True)

    reserved = [r for outcome in outcomes if isinstance(outcome, list) for r in outcome]
    assert sum(r.quantity for r in reserved) == 5
    assert sum(isinstance(o, InsufficientStock) for o in outcomes) == 15
    assert await inventory.check_availability([EARBUDS.asin]) == {
        EARBUDS.asin: {"wh-east": 0, "wh-west": 0}
    }


async def test_replayed_key_returns_the_original_reservation_even_when_sold_out(
    inventory: InventoryService, pool: Pool
) -> None:
    first = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 5)])

    replay = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 5)])

    assert replay == first
    assert await _rows_for_key(pool, "t:c1") == 2


async def test_simultaneous_identical_retries_create_one_set_of_rows(
    inventory: InventoryService, pool: Pool
) -> None:
    line = [LineItem(EARBUDS.asin, 4)]

    first, second = await asyncio.gather(
        inventory.reserve(ALICE, "t:c1", line), inventory.reserve(ALICE, "t:c1", line)
    )

    assert first == second
    assert await _rows_for_key(pool, "t:c1") == 2  # wh-east and wh-west, once


async def test_a_shoppers_own_reservations_still_count_when_they_reserve_again(
    inventory: InventoryService,
) -> None:
    await inventory.reserve(ALICE, "alice-1", [LineItem(EARBUDS.asin, 3)])

    with pytest.raises(InsufficientStock):
        await inventory.reserve(ALICE, "alice-2", [LineItem(EARBUDS.asin, 3)])


async def test_a_key_used_by_another_user_is_a_conflict(inventory: InventoryService) -> None:
    await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 1)])

    with pytest.raises(Conflict):
        await inventory.reserve("user:bob", "t:c1", [LineItem(EARBUDS.asin, 1)])


async def test_expired_reservations_stop_counting(inventory: InventoryService, pool: Pool) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO inventory.reservations "
            "(user_id, warehouse_id, asin, quantity, idempotency_key, expires_at) "
            "VALUES (%s, 'wh-east', %s, 3, 'old:c1', now() - interval '1 minute')",
            (ALICE, EARBUDS.asin),
        )

    assert (await inventory.check_availability([EARBUDS.asin]))[EARBUDS.asin]["wh-east"] == 3
    reservations = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 5)])
    assert sum(r.quantity for r in reservations) == 5


async def test_repeated_asins_in_one_call_reserve_their_combined_quantity(
    inventory: InventoryService,
) -> None:
    lines = [LineItem(EARBUDS.asin, 2), LineItem(EARBUDS.asin, 2)]

    reservations = await inventory.reserve(ALICE, "t:c1", lines)

    assert _split(reservations) == [
        ("wh-east", EARBUDS.asin, 3),
        ("wh-west", EARBUDS.asin, 1),
    ]


@pytest.mark.parametrize("kind", ["fake", "postgres"])
async def test_fake_inventory_store_matches_postgres_repository_contract(
    kind: str, inventory: InventoryService, pool: Pool
) -> None:
    """`FakeInventoryStore` enforces the same depletion, `excluding_user`, and replay rules."""
    store: InventoryStore = (
        FakeInventoryStore(
            {EARBUDS.asin: {"wh-east": 3, "wh-west": 2}, HEADPHONES.asin: {"wh-east": 1}}
        )
        if kind == "fake"
        else InventoryRepository(pool)
    )
    held = await store.reserve(ALICE, "k1", [LineItem(EARBUDS.asin, 4)], allocate, RESERVATION_TTL)
    assert _split(held) == [("wh-east", EARBUDS.asin, 3), ("wh-west", EARBUDS.asin, 1)]
    assert await store.get_availability([EARBUDS.asin]) == {
        EARBUDS.asin: {"wh-east": 0, "wh-west": 1}
    }
    assert await store.get_availability([EARBUDS.asin], excluding_user=ALICE) == {
        EARBUDS.asin: {"wh-east": 3, "wh-west": 2}
    }
    with pytest.raises(InsufficientStock):
        await store.reserve(ALICE, "k2", [LineItem(EARBUDS.asin, 2)], allocate, RESERVATION_TTL)
    await store.reserve("user:bob", "k3", [LineItem(EARBUDS.asin, 1)], allocate, RESERVATION_TTL)
    assert (
        await store.reserve(ALICE, "k1", [LineItem(EARBUDS.asin, 4)], allocate, RESERVATION_TTL)
        == held
    )
    await store.reserve(
        ALICE, "expired", [LineItem(HEADPHONES.asin, 1)], allocate, timedelta(seconds=-1)
    )
    assert await store.get_availability([HEADPHONES.asin]) == {HEADPHONES.asin: {"wh-east": 1}}


async def test_reservation_key_cannot_be_reused_for_different_items(
    inventory: InventoryService,
) -> None:
    await inventory.reserve(ALICE, "one", [LineItem(EARBUDS.asin, 4)])
    for item in [LineItem(EARBUDS.asin, 3), LineItem(HEADPHONES.asin, 1)]:
        with pytest.raises(Conflict):
            await inventory.reserve(ALICE, "one", [item])


async def test_price_conflict_does_not_hold_stock(inventory: InventoryService, pool: Pool) -> None:
    with pytest.raises(Conflict, match="Prices changed"):
        await inventory.reserve(
            ALICE, "stale", [LineItem(EARBUDS.asin, 1)], approved_prices={EARBUDS.asin: None}
        )
    assert await _rows_for_key(pool, "stale") == 0


async def test_disjoint_orders_cannot_race_on_one_key(
    inventory: InventoryService, pool: Pool
) -> None:
    results = await asyncio.gather(
        *(inventory.reserve(ALICE, "same", [LineItem(p.asin, 1)]) for p in (EARBUDS, HEADPHONES)),
        return_exceptions=True,
    )
    assert sum(isinstance(r, Conflict) for r in results) == 1
    assert await _rows_for_key(pool, "same") == 1
