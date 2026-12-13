from decimal import Decimal

from langchain_core.runnables import RunnableConfig

from shopassist.agents.specs import SPECS
from shopassist.agents.tools.registry import run_tool
from tests.fakes.context import fake_context
from tests.fakes.llm import tool_call
from tests.fakes.ports import (
    FakeCartStore,
    FakeCatalog,
    FakeIndex,
    FakeInventoryStore,
    make_product,
)

TOOLS = {tool_def.name: tool_def for spec in SPECS.values() for tool_def in spec.tools}
EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
STOCK = {EARBUDS.asin: {"wh-west": 2, "wh-east": 3}}


def _store_and_config(
    in_cart: int = 0,
) -> tuple[FakeCartStore, FakeInventoryStore, RunnableConfig]:
    carts = FakeCartStore([EARBUDS])
    if in_cart:
        carts.lines["user:alice"] = {EARBUDS.asin: (in_cart, Decimal("49.99"))}
    store = FakeInventoryStore(STOCK, carts)
    context = fake_context(
        FakeIndex([]), FakeCatalog([EARBUDS]), carts=carts, inventory=store, thread_id="t1"
    )
    return carts, store, context.to_config()


async def test_availability_lists_each_warehouse_and_unstocked_products() -> None:
    _, _, config = _store_and_config()
    call = tool_call("check_availability", "c1", asins=[EARBUDS.asin, "B0NOP00001"])

    message = await run_tool(TOOLS, call, config)

    assert message.content == (
        f"[{EARBUDS.asin}] wh-east 3, wh-west 2 (total 5)\n[B0NOP00001] not stocked"
    )
    assert message.artifact["asins"] == [EARBUDS.asin]


async def test_reservation_moves_items_from_cart_and_replay_uses_thread_and_call_id() -> None:
    carts, store, config = _store_and_config(in_cart=5)
    call = tool_call("reserve_items", "r1", items=[{"asin": EARBUDS.asin, "quantity": 4}])

    first = await run_tool(TOOLS, call, config)
    replay = await run_tool(TOOLS, call, config)

    assert list(store.reservations) == ["t1:r1"]
    assert replay.content == first.content
    assert str(first.content).startswith(f"[{EARBUDS.asin}] 3 reserved at wh-east until ")
    assert first.artifact == {"asins": [EARBUDS.asin]}
    assert [(i.asin, i.quantity) for i in (await carts.get("user:alice")).items] == [
        (EARBUDS.asin, 1)
    ]


async def test_insufficient_stock_is_an_observation_and_leaves_cart_alone() -> None:
    carts, _, config = _store_and_config(in_cart=6)
    call = tool_call("reserve_items", "r1", items=[{"asin": EARBUDS.asin, "quantity": 6}])

    message = await run_tool(TOOLS, call, config)

    assert message.content == f"ERROR[insufficient_stock]: {EARBUDS.asin}: requested 6, available 5"
    assert [(i.asin, i.quantity) for i in (await carts.get("user:alice")).items] == [
        (EARBUDS.asin, 6)
    ]


async def test_reserving_item_not_in_cart_returns_not_in_cart_error() -> None:
    _, store, config = _store_and_config(in_cart=1)
    call = tool_call("reserve_items", "r1", items=[{"asin": EARBUDS.asin, "quantity": 2}])

    message = await run_tool(TOOLS, call, config)

    assert message.content == f"ERROR[not_in_cart]: {EARBUDS.asin}: requested 2, in cart 1"
    assert store.reservations == {}
