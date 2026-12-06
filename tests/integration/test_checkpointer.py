"""LangGraph's Postgres checkpointer on the app's shared pool, as the `app` role."""

from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

from shopassist.agents.graph import ParentGraph, build_graph, checkpoint_serializer
from shopassist.agents.state import TurnContext
from shopassist.config import AgentSettings
from shopassist.infra.db import Pool
from shopassist.llm.gateway import LLMGateway
from tests.fakes.context import fake_context
from tests.fakes.llm import (
    ScriptedChatModel,
    delegate_reply,
    report_reply,
    tool_call,
    tool_call_reply,
)
from tests.fakes.ports import FakeCartStore, FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")


async def test_setup_creates_its_tables_in_the_langgraph_schema(pool: Pool) -> None:
    await AsyncPostgresSaver(pool).setup()

    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_name LIKE 'checkpoint%%'"
        )
        rows = await cursor.fetchall()
    assert rows
    assert {row["table_schema"] for row in rows} == {"langgraph"}


async def test_an_approval_survives_a_restart_between_interrupt_and_resume(pool: Pool) -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("Added.")]
    )
    workers = ScriptedChatModel(
        replies=[
            tool_call_reply(
                tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}])
            ),
            report_reply("done", "Cart: Voltix Buds Pro × 1", [EARBUDS.asin]),
        ]
    )
    gateway = LLMGateway({"router-fast": coordinator, "agent-default": workers})
    carts = FakeCartStore([EARBUDS])
    config = fake_context(
        FakeIndex([]), FakeCatalog([EARBUDS]), carts=carts, thread_id=str(uuid4())
    ).to_config()

    def new_graph() -> ParentGraph:  # a fresh process reading the same database
        saver = AsyncPostgresSaver(pool, serde=checkpoint_serializer())
        return build_graph(gateway, AgentSettings(), saver)

    await AsyncPostgresSaver(pool).setup()
    turn = TurnContext(turn_id=str(uuid4()))
    await new_graph().ainvoke({"messages": [HumanMessage("Add the buds")], "turn": turn}, config)
    assert carts.add_calls == 0

    state = await new_graph().ainvoke(Command(resume={"a1": {"approved": True}}), config)

    assert carts.add_calls == 1
    assert state["turn"].turn_id == turn.turn_id
    assert state["turn"].answer == "Added."
    assert state["product_context"] == {EARBUDS.asin: "Voltix Buds Pro ($49.99)"}
