"""Reservations against real Postgres: all-or-nothing, idempotent, and safe under concurrency."""

import asyncio
from datetime import timedelta
from decimal import Decimal

import pytest

from shopassist.domain.errors import Conflict, InsufficientStock, NotInCart
from shopassist.domain.models import LineItem, Reservation, StockLevel
from shopassist.domain.ports import CartStore, InventoryStore
from shopassist.infra.db import Pool
from shopassist.infra.repositories.carts import CartRepository
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.seed_inventory import WAREHOUSES
from tests.fakes.ports import FakeCartStore, FakeInventoryStore, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
HEADPHONES = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")
PRICES = {EARBUDS.asin: Decimal("49.99"), HEADPHONES.asin: Decimal("129.00")}
ALICE = "user:alice"


@pytest.fixture
async def inventory(pool: Pool) -> InventoryStore:
    """5 earbuds (3 in wh-east, 2 in wh-west) and 1 pair of headphones."""
    await CatalogRepository(pool).upsert_many([EARBUDS, HEADPHONES])
    stock = [
        StockLevel("wh-east", EARBUDS.asin, 3),
        StockLevel("wh-west", EARBUDS.asin, 2),
        StockLevel("wh-east", HEADPHONES.asin, 1),
    ]
    repository = InventoryRepository(pool)
    await repository.seed(WAREHOUSES, stock)
    return repository


async def _put_in_cart(carts: CartStore, user_id: str, items: list[LineItem]) -> None:
    await carts.add(user_id, items, PRICES)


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


async def test_reservation_splits_across_warehouses_and_moves_units_out_of_cart(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 5)])

    reservations = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 4)])

    assert _split(reservations) == [
        ("wh-east", EARBUDS.asin, 3),
        ("wh-west", EARBUDS.asin, 1),
    ]
    assert await inventory.get_availability([EARBUDS.asin]) == {
        EARBUDS.asin: {"wh-east": 0, "wh-west": 1}
    }
    assert [(i.asin, i.quantity) for i in (await carts.get(ALICE)).items] == [(EARBUDS.asin, 1)]


async def test_reserving_without_enough_units_in_cart_fails_and_changes_nothing(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 1)])

    with pytest.raises(NotInCart) as exc:
        await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 2)])

    assert (exc.value.asin, exc.value.requested, exc.value.in_cart) == (EARBUDS.asin, 2, 1)
    assert await _rows_for_key(pool, "t:c1") == 0
    assert [(i.asin, i.quantity) for i in (await carts.get(ALICE)).items] == [(EARBUDS.asin, 1)]


async def test_one_unfillable_line_reserves_nothing_and_leaves_cart_untouched(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    lines = [LineItem(EARBUDS.asin, 1), LineItem(HEADPHONES.asin, 2)]
    await _put_in_cart(carts, ALICE, lines)

    with pytest.raises(InsufficientStock):
        await inventory.reserve(ALICE, "t:c1", lines)

    assert await _rows_for_key(pool, "t:c1") == 0
    assert sum((await inventory.get_availability([EARBUDS.asin]))[EARBUDS.asin].values()) == 5
    assert [(i.asin, i.quantity) for i in (await carts.get(ALICE)).items] == [
        (EARBUDS.asin, 1),
        (HEADPHONES.asin, 2),
    ]


async def test_20_concurrent_reservations_for_5_units_reserve_exactly_5(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    for i in range(20):
        await _put_in_cart(carts, f"user:{i}", [LineItem(EARBUDS.asin, 1)])
    attempts = [
        inventory.reserve(f"user:{i}", f"t{i}:c1", [LineItem(EARBUDS.asin, 1)]) for i in range(20)
    ]

    outcomes = await asyncio.gather(*attempts, return_exceptions=True)

    reserved = [r for outcome in outcomes if isinstance(outcome, list) for r in outcome]
    assert sum(r.quantity for r in reserved) == 5
    assert sum(isinstance(o, InsufficientStock) for o in outcomes) == 15
    assert await inventory.get_availability([EARBUDS.asin]) == {
        EARBUDS.asin: {"wh-east": 0, "wh-west": 0}
    }


async def test_replayed_key_returns_the_original_reservation_without_re_decrementing_cart(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 5)])
    first = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 5)])

    replay = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 5)])

    assert replay == first
    assert await _rows_for_key(pool, "t:c1") == 2
    assert (await carts.get(ALICE)).items == ()


async def test_simultaneous_identical_retries_create_one_set_of_rows_and_decrement_cart_once(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 5)])
    line = [LineItem(EARBUDS.asin, 4)]

    first, second = await asyncio.gather(
        inventory.reserve(ALICE, "t:c1", line), inventory.reserve(ALICE, "t:c1", line)
    )

    assert first == second
    assert await _rows_for_key(pool, "t:c1") == 2  # wh-east and wh-west, once
    assert [(i.asin, i.quantity) for i in (await carts.get(ALICE)).items] == [(EARBUDS.asin, 1)]


async def test_a_shoppers_own_reservations_still_count_when_they_reserve_again(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 6)])
    await inventory.reserve(ALICE, "alice-1", [LineItem(EARBUDS.asin, 3)])

    with pytest.raises(InsufficientStock):
        await inventory.reserve(ALICE, "alice-2", [LineItem(EARBUDS.asin, 3)])


async def test_a_key_used_by_another_user_is_a_conflict(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 1)])
    await _put_in_cart(carts, "user:bob", [LineItem(EARBUDS.asin, 1)])
    await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 1)])

    with pytest.raises(Conflict):
        await inventory.reserve("user:bob", "t:c1", [LineItem(EARBUDS.asin, 1)])


async def test_expired_reservations_stop_counting(inventory: InventoryStore, pool: Pool) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO inventory.reservations "
            "(user_id, warehouse_id, asin, quantity, idempotency_key, expires_at) "
            "VALUES (%s, 'wh-east', %s, 3, 'old:c1', now() - interval '1 minute')",
            (ALICE, EARBUDS.asin),
        )
    await _put_in_cart(CartRepository(pool), ALICE, [LineItem(EARBUDS.asin, 5)])

    assert (await inventory.get_availability([EARBUDS.asin]))[EARBUDS.asin]["wh-east"] == 3
    reservations = await inventory.reserve(ALICE, "t:c1", [LineItem(EARBUDS.asin, 5)])
    assert sum(r.quantity for r in reservations) == 5


async def test_repeated_asins_in_one_call_reserve_their_combined_quantity(
    inventory: InventoryStore, pool: Pool
) -> None:
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 4)])
    lines = [LineItem(EARBUDS.asin, 2), LineItem(EARBUDS.asin, 2)]

    reservations = await inventory.reserve(ALICE, "t:c1", lines)

    assert _split(reservations) == [
        ("wh-east", EARBUDS.asin, 3),
        ("wh-west", EARBUDS.asin, 1),
    ]
    assert (await carts.get(ALICE)).items == ()


@pytest.mark.parametrize("kind", ["fake", "postgres"])
async def test_fake_inventory_store_matches_postgres_repository_contract(
    kind: str, inventory: InventoryStore, pool: Pool
) -> None:
    """`FakeInventoryStore` enforces the same cart-move, depletion, and replay rules."""
    carts: CartStore
    store: InventoryStore
    if kind == "fake":
        carts = FakeCartStore([EARBUDS, HEADPHONES])
        store = FakeInventoryStore(
            {EARBUDS.asin: {"wh-east": 3, "wh-west": 2}, HEADPHONES.asin: {"wh-east": 1}}, carts
        )
    else:
        carts = CartRepository(pool)
        store = inventory

    with pytest.raises(NotInCart):
        await store.reserve(ALICE, "empty", [LineItem(EARBUDS.asin, 1)])

    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 6), LineItem(HEADPHONES.asin, 1)])
    await _put_in_cart(carts, "user:bob", [LineItem(EARBUDS.asin, 1)])

    held = await store.reserve(ALICE, "k1", [LineItem(EARBUDS.asin, 4)])
    assert _split(held) == [("wh-east", EARBUDS.asin, 3), ("wh-west", EARBUDS.asin, 1)]
    assert [(i.asin, i.quantity) for i in (await carts.get(ALICE)).items] == [
        (EARBUDS.asin, 2),
        (HEADPHONES.asin, 1),
    ]
    assert await store.get_availability([EARBUDS.asin]) == {
        EARBUDS.asin: {"wh-east": 0, "wh-west": 1}
    }
    with pytest.raises(InsufficientStock):
        await store.reserve(ALICE, "k2", [LineItem(EARBUDS.asin, 2)])
    await store.reserve("user:bob", "k3", [LineItem(EARBUDS.asin, 1)])
    assert (await carts.get("user:bob")).items == ()
    assert await store.reserve(ALICE, "k1", [LineItem(EARBUDS.asin, 4)]) == held
    await store.reserve(ALICE, "expired", [LineItem(HEADPHONES.asin, 1)], ttl=timedelta(seconds=-1))
    assert await store.get_availability([HEADPHONES.asin]) == {HEADPHONES.asin: {"wh-east": 1}}
    assert await store.list_reservations(ALICE) == held
    assert len(await store.list_reservations("user:bob")) == 1


async def test_reservation_key_cannot_be_reused_for_different_items(
    inventory: InventoryStore, pool: Pool
) -> None:
    await _put_in_cart(CartRepository(pool), ALICE, [LineItem(EARBUDS.asin, 4)])
    await inventory.reserve(ALICE, "one", [LineItem(EARBUDS.asin, 4)])
    for item in [LineItem(EARBUDS.asin, 3), LineItem(HEADPHONES.asin, 1)]:
        with pytest.raises(Conflict):
            await inventory.reserve(ALICE, "one", [item])


async def test_concurrent_reverse_order_cart_adds_and_reservations_do_not_deadlock(
    pool: Pool,
) -> None:
    await CatalogRepository(pool).upsert_many([EARBUDS, HEADPHONES])
    inventory = InventoryRepository(pool)
    await inventory.seed(
        WAREHOUSES,
        [StockLevel("wh-east", EARBUDS.asin, 50), StockLevel("wh-east", HEADPHONES.asin, 50)],
    )
    carts = CartRepository(pool)
    await _put_in_cart(carts, ALICE, [LineItem(EARBUDS.asin, 10), LineItem(HEADPHONES.asin, 10)])
    # Reverse ASIN order (HEADPHONES > EARBUDS) against reserve's ORDER BY asin lock.
    reverse_add = [LineItem(HEADPHONES.asin, 1), LineItem(EARBUDS.asin, 1)]
    reserve_both = [LineItem(EARBUDS.asin, 1), LineItem(HEADPHONES.asin, 1)]

    outcomes = await asyncio.gather(
        *[carts.add(ALICE, reverse_add, PRICES) for _ in range(5)],
        *[inventory.reserve(ALICE, f"conc:{i}", reserve_both) for i in range(5)],
    )

    assert len(outcomes) == 10
    assert [(i.asin, i.quantity) for i in (await carts.get(ALICE)).items] == [
        (EARBUDS.asin, 10),
        (HEADPHONES.asin, 10),
    ]
    assert len(await inventory.list_reservations(ALICE)) == 10
