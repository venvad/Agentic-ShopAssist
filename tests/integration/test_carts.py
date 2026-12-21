"""The cart repository and cart tools against real Postgres."""

import asyncio
from decimal import Decimal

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
        inventory=InventoryRepository(pool),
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
    await run_tool(CART_TOOLS, add, config)

    remove = tool_call("remove_from_cart", "r1", asin=EARBUDS.asin, quantity=2)
    message = await run_tool(CART_TOOLS, remove, config)

    assert message.content == f"[{EARBUDS.asin}] Voltix Buds Pro × 1 @ $49.99\nTotal: $49.99"


async def test_cart_tool_lines_carry_the_asins_in_their_artifact(pool: Pool) -> None:
    await _seed(pool)
    config = _context(pool).to_config()
    add = tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 2}])

    await run_tool(CART_TOOLS, add, config)
    message = await run_tool(CART_TOOLS, tool_call("get_cart", "g1"), config)

    assert message.content == (f"[{EARBUDS.asin}] Voltix Buds Pro × 2 @ $49.99\nTotal: $99.98")
    assert message.artifact == {"asins": [EARBUDS.asin]}


async def test_unpriced_product_cannot_be_added(pool: Pool) -> None:
    await _seed(pool)
    add = tool_call("add_to_cart", "a1", items=[{"asin": UNPRICED.asin, "quantity": 1}])

    message = await run_tool(CART_TOOLS, add, _context(pool).to_config())

    assert message.content.startswith("ERROR[not_purchasable]: ")
    assert (await CartRepository(pool).get("user:alice")).items == ()


async def test_stock_held_by_reservations_limits_what_can_be_added(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    inventory = InventoryRepository(pool)
    # Seed 49 units held across shoppers (cart max is 20 per line).
    for i, qty in enumerate((20, 20, 9)):
        user = f"user:holder-{i}"
        await carts.add(user, [LineItem(HEADPHONES.asin, qty)], PRICES)
        await inventory.reserve(user, f"hold-{i}", [LineItem(HEADPHONES.asin, qty)])

    add = tool_call("add_to_cart", "a1", items=[{"asin": HEADPHONES.asin, "quantity": 2}])
    message = await run_tool(CART_TOOLS, add, _context(pool).to_config())

    assert (
        message.content == f"ERROR[insufficient_stock]: {HEADPHONES.asin}: requested 2, available 1"
    )
    assert (await carts.get("user:alice")).items == ()


async def test_a_shoppers_own_reservation_reduces_remaining_stock_for_new_cart_adds(
    pool: Pool,
) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    inventory = InventoryRepository(pool)
    for i, qty in enumerate((20, 20, 10)):
        await carts.add("user:alice", [LineItem(HEADPHONES.asin, qty)], PRICES)
        await inventory.reserve("user:alice", f"alice-{i}", [LineItem(HEADPHONES.asin, qty)])

    add = tool_call("add_to_cart", "a1", items=[{"asin": HEADPHONES.asin, "quantity": 1}])
    alices = await run_tool(CART_TOOLS, add, _context(pool).to_config())
    bobs = await run_tool(CART_TOOLS, add, _context(pool, "user:bob").to_config())

    expected = f"ERROR[insufficient_stock]: {HEADPHONES.asin}: requested 1, available 0"
    assert alices.content == expected
    assert bobs.content == expected


async def test_availability_counts_all_active_reservations_and_keeps_unreserved_products(
    pool: Pool,
) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    inventory = InventoryRepository(pool)
    await carts.add("user:bob", [LineItem(HEADPHONES.asin, 10)], PRICES)
    await inventory.reserve("user:bob", "bob-1", [LineItem(HEADPHONES.asin, 10)])
    await carts.add("user:alice", [LineItem(HEADPHONES.asin, 5)], PRICES)
    await inventory.reserve("user:alice", "alice-1", [LineItem(HEADPHONES.asin, 5)])

    assert await inventory.get_availability([EARBUDS.asin, HEADPHONES.asin]) == {
        EARBUDS.asin: {"wh-east": 50},
        HEADPHONES.asin: {"wh-east": 35},
    }


async def test_repository_turns_quantity_check_violation_into_conflict(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    await carts.add("user:alice", [LineItem(EARBUDS.asin, 15)], PRICES)

    with pytest.raises(Conflict):
        await carts.add("user:alice", [LineItem(EARBUDS.asin, 6)], PRICES)


async def test_adding_more_units_updates_the_line_to_the_current_price(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    line = [LineItem(EARBUDS.asin, 1)]
    await carts.add("user:alice", line, PRICES)

    await carts.add("user:alice", line, {EARBUDS.asin: Decimal("79.99")})
    [item] = (await carts.get("user:alice")).items
    assert (item.quantity, item.unit_price) == (2, Decimal("79.99"))


async def test_a_replayed_add_changes_nothing_but_a_new_call_adds_again(pool: Pool) -> None:
    await _seed(pool)
    config = _context(pool).to_config()
    items = [{"asin": EARBUDS.asin, "quantity": 2}]

    first = await run_tool(CART_TOOLS, tool_call("add_to_cart", "a1", items=items), config)
    replayed = await run_tool(CART_TOOLS, tool_call("add_to_cart", "a1", items=items), config)
    assert replayed.content == first.content

    await run_tool(CART_TOOLS, tool_call("add_to_cart", "a2", items=items), config)
    [line] = (await CartRepository(pool).get("user:alice")).items
    assert line.quantity == 4


async def test_concurrent_adds_with_one_key_add_once(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    line = [LineItem(EARBUDS.asin, 1)]

    await asyncio.gather(
        *(carts.add("user:alice", line, PRICES, idempotency_key="t:a1") for _ in range(5))
    )

    assert [i.quantity for i in (await carts.get("user:alice")).items] == [1]


async def test_a_refused_add_can_be_retried_with_the_same_key(pool: Pool) -> None:
    await _seed(pool)
    carts = CartRepository(pool)
    await carts.add("user:alice", [LineItem(EARBUDS.asin, 20)], PRICES)
    line = [LineItem(EARBUDS.asin, 1)]
    with pytest.raises(Conflict):
        await carts.add("user:alice", line, PRICES, idempotency_key="t:a1")
    await carts.remove("user:alice", EARBUDS.asin, 5)

    await carts.add("user:alice", line, PRICES, idempotency_key="t:a1")

    assert [i.quantity for i in (await carts.get("user:alice")).items] == [16]
