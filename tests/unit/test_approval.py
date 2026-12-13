import pytest

from shopassist.agents.approval import (
    ApprovalRequest,
    describe_action,
    read_decisions,
    request_approval,
)
from shopassist.agents.events import ProposedAction
from shopassist.agents.specs import SPECS
from shopassist.agents.tools.registry import ItemsArgs
from tests.fakes.context import fake_context
from tests.fakes.llm import tool_call
from tests.fakes.ports import FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
UNPRICED = make_product("B0NOP00001", "Voltix Mystery Box", price=None)
PRODUCTS = {p.asin: p for p in (EARBUDS, UNPRICED)}
CART_TOOLS = {tool_def.name: tool_def for tool_def in SPECS["cart"].tools}


def _items(*pairs: tuple[str, int]) -> ItemsArgs:
    return ItemsArgs.model_validate({"items": [{"asin": a, "quantity": q} for a, q in pairs]})


def test_description_names_each_product_with_its_catalog_price() -> None:
    args = _items((EARBUDS.asin, 2), (UNPRICED.asin, 1), ("B0UNKNOWN1", 3))

    assert describe_action(CART_TOOLS["add_to_cart"], args, PRODUCTS) == (
        "Add to cart: 2 × Voltix Buds Pro ($49.99 each); "
        "1 × Voltix Mystery Box (price unavailable); 3 × B0UNKNOWN1"
    )
    assert describe_action(
        CART_TOOLS["reserve_items"], _items((EARBUDS.asin, 1)), PRODUCTS
    ).startswith("Reserve: 1 × Voltix Buds Pro")


def test_decisions_must_match_proposed_actions_exactly() -> None:
    request = ApprovalRequest(
        actions=[
            ProposedAction(action_id=i, tool="add_to_cart", args={}, description="")
            for i in ("a1", "a2")
        ]
    )

    with pytest.raises(ValueError, match=r"no decision for actions \['a2'\]"):
        read_decisions({"a1": {"approved": True}}, request)
    with pytest.raises(ValueError, match=r"unexpected decision for actions \['a3'\]"):
        read_decisions(
            {"a1": {"approved": True}, "a2": {"approved": False}, "a3": {"approved": True}},
            request,
        )


async def test_invalid_gated_call_is_answered_with_an_error_instead_of_asking() -> None:
    # interrupt() outside a graph would raise, so returning at all shows nobody was asked.
    config = fake_context(FakeIndex([]), FakeCatalog([EARBUDS])).to_config()
    calls = [
        tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 50}]),
        tool_call("get_cart", "g1"),
    ]

    observations = await request_approval(CART_TOOLS, calls, config)

    assert [(m.tool_call_id, m.content) for m in observations] == [
        (
            "a1",
            "ERROR[invalid_arguments]: items.0.quantity: Input should be less than or equal to 20",
        )
    ]


async def test_reserve_not_in_cart_is_answered_with_an_error_instead_of_asking() -> None:
    # interrupt() outside a graph would raise, so returning shows the shopper was never asked.
    config = fake_context(FakeIndex([]), FakeCatalog([EARBUDS])).to_config()
    calls = [tool_call("reserve_items", "r1", items=[{"asin": EARBUDS.asin, "quantity": 2}])]

    observations = await request_approval(CART_TOOLS, calls, config)

    assert [(m.tool_call_id, m.content) for m in observations] == [
        ("r1", f"ERROR[not_in_cart]: {EARBUDS.asin}: requested 2, in cart 0")
    ]


def test_repeated_products_have_one_quantity_limit_and_one_approval_line() -> None:
    args = _items((EARBUDS.asin, 9), (EARBUDS.asin, 11))
    assert (
        describe_action(CART_TOOLS["reserve_items"], args, PRODUCTS)
        == "Reserve: 20 × Voltix Buds Pro ($49.99 each)"
    )
    with pytest.raises(ValueError, match="20"):
        _items((EARBUDS.asin, 9), (EARBUDS.asin, 12))
