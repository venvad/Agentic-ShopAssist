from shopassist.agents.context import RequestContext
from shopassist.agents.specs import SPECS
from shopassist.agents.tools.registry import run_tool
from shopassist.retrieval.rerank import NoopReranker
from shopassist.services.catalog_service import CatalogService
from tests.fakes.llm import tool_call
from tests.fakes.ports import FakeCatalog, FakeIndex, make_product

TOOLS = {tool_def.name: tool_def for tool_def in SPECS["qna"].tools}
EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro")


async def test_a_successful_call_returns_the_tool_text_and_asins() -> None:
    catalog = CatalogService(FakeIndex([EARBUDS.asin]), FakeCatalog([EARBUDS]), NoopReranker())
    config = RequestContext(catalog=catalog).to_config()

    message = await run_tool(TOOLS, tool_call("search_products", "c1", query="earbuds"), config)

    assert message.tool_call_id == "c1"
    assert message.content.startswith("[B0EAR00001] Voltix Buds Pro")
    assert message.artifact == {"asins": ["B0EAR00001"]}
    assert message.status == "success"


async def test_an_unexpected_failure_becomes_an_internal_error_observation() -> None:
    # Without a request context the tool raises; the turn must carry on regardless.
    message = await run_tool(TOOLS, tool_call("search_products", "c1", query="earbuds"), {})

    assert message.content == "ERROR[internal]: tool failed"
    assert message.artifact == {"asins": []}
    assert message.status == "error"


async def test_invalid_arguments_name_the_field_for_the_model() -> None:
    call = tool_call("search_reviews", "c1", query="battery", asins=[])

    message = await run_tool(TOOLS, call, {})

    assert message.content == (
        "ERROR[invalid_arguments]: asins: List should have at least 1 item after validation, not 0"
    )
    assert message.artifact == {"asins": []}


async def test_an_unknown_tool_is_reported_without_running_anything() -> None:
    message = await run_tool(TOOLS, tool_call("add_to_cart", "c1", asin="B0EAR00001"), {})

    assert message.content == "ERROR[unknown_tool]: there is no tool named 'add_to_cart'"
    assert message.tool_call_id == "c1"
