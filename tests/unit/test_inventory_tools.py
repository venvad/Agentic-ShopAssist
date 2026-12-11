from langchain_core.runnables import RunnableConfig

from shopassist.agents.specs import SPECS
from shopassist.agents.tools.registry import run_tool
from tests.fakes.context import fake_context
from tests.fakes.llm import tool_call
from tests.fakes.ports import FakeCatalog, FakeIndex, FakeInventoryStore

TOOLS = {tool_def.name: tool_def for spec in SPECS.values() for tool_def in spec.tools}
STOCK = {"B0EAR00001": {"wh-west": 2, "wh-east": 3}}


def _store_and_config() -> tuple[FakeInventoryStore, RunnableConfig]:
    store = FakeInventoryStore(STOCK)
    context = fake_context(FakeIndex([]), FakeCatalog([]), inventory=store, thread_id="t1")
    return store, context.to_config()


async def test_availability_lists_each_warehouse_and_unstocked_products() -> None:
    _, config = _store_and_config()
    call = tool_call("check_availability", "c1", asins=["B0EAR00001", "B0NOP00001"])

    message = await run_tool(TOOLS, call, config)

    assert message.content == (
        "[B0EAR00001] wh-east 3, wh-west 2 (total 5)\n[B0NOP00001] not stocked"
    )
    assert message.artifact == {"asins": ["B0EAR00001"]}


async def test_reservation_replay_uses_the_checkpointed_key() -> None:
    store, config = _store_and_config()
    call = tool_call("reserve_items", "r1", items=[{"asin": "B0EAR00001", "quantity": 4}])

    first = await run_tool(TOOLS, call, config, approval=("key", {"B0EAR00001": None}))
    replay = await run_tool(TOOLS, call, config, approval=("key", {"B0EAR00001": None}))

    assert list(store.reservations) == ["key"]
    assert replay.content == first.content
    assert str(first.content).startswith("[B0EAR00001] 3 reserved at wh-east until ")
    assert first.artifact == {"asins": ["B0EAR00001"]}


async def test_insufficient_stock_is_an_observation() -> None:
    _, config = _store_and_config()
    call = tool_call("reserve_items", "r1", items=[{"asin": "B0EAR00001", "quantity": 6}])

    message = await run_tool(TOOLS, call, config, approval=("key", {"B0EAR00001": None}))

    assert message.content == "ERROR[insufficient_stock]: B0EAR00001: requested 6, available 5"
