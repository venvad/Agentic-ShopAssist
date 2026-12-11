import pytest

from shopassist.agents.specs import SPECS
from shopassist.agents.tools.cart_tools import add_to_cart
from shopassist.agents.tools.registry import ToolDef, run_tool
from tests.fakes.context import fake_context
from tests.fakes.llm import tool_call
from tests.fakes.ports import FakeCatalog, FakeIndex, make_product

TOOLS = {tool_def.name: tool_def for tool_def in SPECS["qna"].tools}
CART_TOOLS = {tool_def.name: tool_def for tool_def in SPECS["cart"].tools}
EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro")
UNPRICED = make_product("B0NOP00001", "Voltix Mystery Box", price=None)


def test_a_tool_that_needs_approval_cannot_be_capped() -> None:
    with pytest.raises(ValueError, match="add_to_cart: a tool that needs approval"):
        ToolDef(add_to_cart, requires_approval=True, max_calls=3)


async def test_run_tool_returns_text_and_asins() -> None:
    config = fake_context(FakeIndex([EARBUDS.asin]), FakeCatalog([EARBUDS])).to_config()

    message = await run_tool(TOOLS, tool_call("search_products", "c1", query="earbuds"), config)

    assert message.tool_call_id == "c1"
    assert message.content.startswith("[B0EAR00001] Voltix Buds Pro")
    assert message.artifact == {"asins": ["B0EAR00001"]}
    assert message.status == "success"


async def test_unexpected_exception_returns_internal_error_observation() -> None:
    # Without a request context the tool raises; the turn must carry on regardless.
    message = await run_tool(TOOLS, tool_call("search_products", "c1", query="earbuds"), {})

    assert message.content == "ERROR[internal]: tool failed"
    assert message.artifact == {"asins": []}
    assert message.status == "error"


async def test_invalid_arguments_name_field_for_model() -> None:
    call = tool_call("search_reviews", "c1", query="battery", asins=[])

    message = await run_tool(TOOLS, call, {})

    assert message.content == (
        "ERROR[invalid_arguments]: asins: List should have at least 1 item after validation, not 0"
    )
    assert message.artifact == {"asins": []}


async def test_domain_error_becomes_its_coded_observation() -> None:
    config = fake_context(FakeIndex([]), FakeCatalog([UNPRICED])).to_config()
    call = tool_call("add_to_cart", "c1", items=[{"asin": UNPRICED.asin, "quantity": 1}])

    message = await run_tool(CART_TOOLS, call, config, approval=("key", {UNPRICED.asin: None}))

    assert message.content == (
        "ERROR[not_purchasable]: Voltix Mystery Box has no price and can't be bought"
    )
    assert message.artifact == {"asins": []}
    assert message.status == "error"


async def test_unknown_tool_returns_error_without_running() -> None:
    message = await run_tool(TOOLS, tool_call("add_to_cart", "c1", asin="B0EAR00001"), {})

    assert message.content == "ERROR[unknown_tool]: there is no tool named 'add_to_cart'"
    assert message.tool_call_id == "c1"
