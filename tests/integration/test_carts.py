"""The cart repository and cart tools against real Postgres."""

import asyncio
from decimal import Decimal
from typing import Any

import pytest

from shopassist.agents.context import RequestContext
from shopassist.agents.specs import SPECS
from shopassist.agents.tools.registry import run_tool
from shopassist.domain.errors import Conflict
from shopassist.domain.models import LineItem, StockLevel
from shopassist.infra.db import Pool
from shopassist.infra.repositories.carts import CartRepository
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.seed_inventory import WAREHOUSES
from shopassist.retrieval.rerank import NoopReranker
from shopassist.services.cart_service import CartService
from shopassist.services.catalog_service import CatalogService
from shopassist.services.inventory_service import InventoryService
from tests.fakes.llm import tool_call
from tests.fakes.ports import FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
HEADPHONES = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")
UNPRICED = make_product("B0NOP00001", "Voltix Mystery Box", price=None)
CART_TOOLS = {tool_def.name: tool_def for tool_def in SPECS["cart"].tools}
PRICES = {EARBUDS.asin: Decimal("49.99"), HEADPHONES.asin: Decimal("129.00")}


async def _seed(pool: Pool) -> None:
    await CatalogRepository(pool).upsert_many([EARBUDS, HEADPHONES, UNPRICED])
    stock = [StockLevel("wh-east", p.asin, 50) for p in (EARBUDS, HEADPHONES, UNPRICED)]
    await InventoryRepository(pool).seed(WAREHOUSES, stock)


def _context(pool: Pool, user_id: str = "user:alice") -> RequestContext:
    catalog = CatalogRepository(pool)
    return RequestContext(
        user_id=user_id,
        thread_id="thread-1",
        catalog=CatalogService(FakeIndex([]), catalog, NoopReranker()),
        carts=CartService(CartRepository(pool), catalog, InventoryRepository(pool)),
        inventory=InventoryService(InventoryRepository(pool)),
    )


async def test_cart_lines_add_up_per_product_and_per_user(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)

    await carts.add("user:alice", [LineItem(EARBUDS.asin, 1)], PRICES)
    await carts.add("user:alice", [LineItem(EARBUDS.asin, 2), LineItem(HEADPHONES.asin, 1)], PRICES)
    await carts.add("user:bob", [LineItem(HEADPHONES.asin, 1)], PRICES)

    alice = await carts.get("user:alice")
    assert [(i.asin, i.title, i.quantity, i.unit_price) for i in alice.items] == [
        (EARBUDS.asin, "Voltix Buds Pro", 3, Decimal("49.99")),
        (HEADPHONES.asin, "Voltix Over-Ear 700", 1, Decimal("129.00")),
    ]
    assert alice.total == Decimal("278.97")
    assert [i.asin for i in (await carts.get("user:bob")).items] == [HEADPHONES.asin]


async def test_removing_a_line_reports_whether_it_was_there(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    await carts.add("user:alice", [LineItem(EARBUDS.asin, 1)], PRICES)

    assert await carts.remove("user:alice", EARBUDS.asin, None) is True
    assert await carts.remove("user:alice", EARBUDS.asin, None) is False
    assert await carts.remove("user:alice", EARBUDS.asin, 1) is False
    assert (await carts.get("user:alice")).items == ()
    assert (await carts.get("user:nobody")).items == ()


@pytest.mark.parametrize(
    ("quantity", "left"),
    [(2, [(EARBUDS.asin, 1)]), (3, []), (5, []), (None, [])],
    ids=["some", "exactly-all", "more-than-held", "unspecified"],
)
async def test_removing_units_reduces_the_line_until_none_are_left(
    pool: Pool, quantity: int | None, left: list[tuple[str, int]]
) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    await carts.add("user:alice", [LineItem(EARBUDS.asin, 3)], PRICES)

    assert await carts.remove("user:alice", EARBUDS.asin, quantity) is True
    assert [(i.asin, i.quantity) for i in (await carts.get("user:alice")).items] == left


async def test_the_remove_tool_takes_a_quantity(pool: Pool) -> None:
    await _seed(pool)
    config = _context(pool).to_config()
    add = tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 3}])
    await run_tool(CART_TOOLS, add, config, approval=("key", {EARBUDS.asin: EARBUDS.price}))

    remove = tool_call("remove_from_cart", "r1", asin=EARBUDS.asin, quantity=2)
    message = await run_tool(CART_TOOLS, remove, config)

    assert message.content == f"[{EARBUDS.asin}] Voltix Buds Pro × 1 @ $49.99\nTotal: $49.99"


async def test_cart_tool_lines_carry_the_asins_in_their_artifact(pool: Pool) -> None:
    await _seed(pool)
    config = _context(pool).to_config()
    add = tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 2}])

    await run_tool(CART_TOOLS, add, config, approval=("key", {EARBUDS.asin: EARBUDS.price}))
    message = await run_tool(CART_TOOLS, tool_call("get_cart", "g1"), config)

    assert message.content == (f"[{EARBUDS.asin}] Voltix Buds Pro × 2 @ $49.99\nTotal: $99.98")
    assert message.artifact == {"asins": [EARBUDS.asin]}


async def test_unpriced_product_cannot_be_added(pool: Pool) -> None:
    await _seed(pool)
    add = tool_call("add_to_cart", "a1", items=[{"asin": UNPRICED.asin, "quantity": 1}])

    message = await run_tool(
        CART_TOOLS, add, _context(pool).to_config(), approval=("key", {UNPRICED.asin: None})
    )

    assert message.content.startswith("ERROR[not_purchasable]: ")
    assert (await CartRepository(pool).get("user:alice")).items == ()


async def test_stock_held_by_others_limits_what_can_be_added(pool: Pool) -> None:
    await _seed(pool)
    held = [LineItem(HEADPHONES.asin, 49)]
    await InventoryService(InventoryRepository(pool)).reserve("user:bob", "bob-1", held)
    add = tool_call("add_to_cart", "a1", items=[{"asin": HEADPHONES.asin, "quantity": 2}])

    message = await run_tool(
        CART_TOOLS,
        add,
        _context(pool).to_config(),
        approval=("key", {HEADPHONES.asin: HEADPHONES.price}),
    )

    assert (
        message.content == f"ERROR[insufficient_stock]: {HEADPHONES.asin}: requested 2, available 1"
    )
    assert (await CartRepository(pool).get("user:alice")).items == ()


async def test_a_shoppers_own_reservation_does_not_block_their_cart(pool: Pool) -> None:
    await _seed(pool)
    held = [LineItem(HEADPHONES.asin, 50)]  # every unit in stock
    await InventoryService(InventoryRepository(pool)).reserve("user:alice", "alice-1", held)

    def add(quantity: int) -> dict[str, Any]:
        return tool_call(
            "add_to_cart", "a1", items=[{"asin": HEADPHONES.asin, "quantity": quantity}]
        )

    alices = await run_tool(
        CART_TOOLS,
        add(2),
        _context(pool).to_config(),
        approval=("alice", {HEADPHONES.asin: HEADPHONES.price}),
    )
    bobs = await run_tool(
        CART_TOOLS,
        add(1),
        _context(pool, "user:bob").to_config(),
        approval=("bob", {HEADPHONES.asin: HEADPHONES.price}),
    )

    assert alices.content.startswith(f"[{HEADPHONES.asin}] Voltix Over-Ear 700 × 2")
    assert bobs.content == f"ERROR[insufficient_stock]: {HEADPHONES.asin}: requested 1, available 0"


async def test_availability_can_leave_out_one_users_reservations(pool: Pool) -> None:
    await _seed(pool)
    reserve = InventoryService(InventoryRepository(pool)).reserve
    await reserve("user:bob", "bob-1", [LineItem(HEADPHONES.asin, 10)])
    await reserve("user:alice", "alice-1", [LineItem(HEADPHONES.asin, 5)])
    inventory = InventoryRepository(pool)
    asins = [EARBUDS.asin, HEADPHONES.asin]

    everyone = await inventory.get_availability(asins)
    for_alice = await inventory.get_availability(asins, excluding_user="user:alice")

    assert everyone == {EARBUDS.asin: {"wh-east": 50}, HEADPHONES.asin: {"wh-east": 35}}
    # Earbuds have no reservations at all and must still be listed (the filter is in the join).
    assert for_alice == {EARBUDS.asin: {"wh-east": 50}, HEADPHONES.asin: {"wh-east": 40}}


async def test_repository_turns_quantity_check_violation_into_conflict(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    await carts.add("user:alice", [LineItem(EARBUDS.asin, 15)], PRICES)

    with pytest.raises(Conflict):
        await carts.add("user:alice", [LineItem(EARBUDS.asin, 6)], PRICES)


async def test_replayed_cart_add_survives_a_restart_and_a_full_cart(pool: Pool) -> None:
    await _seed(pool)
    line = [LineItem(EARBUDS.asin, 20)]
    await _context(pool).carts.add("user:alice", line, idempotency_key="first")
    cart = await _context(pool).carts.add("user:alice", line, idempotency_key="first")
    assert cart.items[0].quantity == 20
    await _context(pool).carts.remove("user:alice", EARBUDS.asin)
    replay = await _context(pool).carts.add("user:alice", line, idempotency_key="first")
    assert not replay.items


async def test_concurrent_cart_retries_add_once_and_refuse_different_lines(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    line = [LineItem(EARBUDS.asin, 2)]
    await asyncio.gather(*(carts.add("alice", line, PRICES, "same") for _ in range(4)))
    with pytest.raises(Conflict):
        await carts.add("alice", [LineItem(HEADPHONES.asin, 1)], PRICES, "same")
    assert [item.quantity for item in (await carts.get("alice")).items] == [2]


async def test_price_conflict_rolls_back_cart_and_receipt(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    line = [LineItem(EARBUDS.asin, 2)]
    with pytest.raises(Conflict, match="Prices changed"):
        await carts.add("alice", line, {EARBUDS.asin: Decimal("39.99")}, "same")
    assert not await carts.was_added("alice", "same", {EARBUDS.asin: 2})
    assert not (await carts.get("alice")).items


async def test_add_cannot_reprice_units_already_in_the_cart(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    line = [LineItem(EARBUDS.asin, 1)]
    await carts.add("alice", line, PRICES)
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE catalog.products SET price = 79.99 WHERE asin = %s", (EARBUDS.asin,)
        )

    with pytest.raises(Conflict, match="different price"):
        await carts.add("alice", line, {EARBUDS.asin: Decimal("79.99")}, "second")
    [item] = (await carts.get("alice")).items
    assert (item.quantity, item.unit_price) == (1, EARBUDS.price)
