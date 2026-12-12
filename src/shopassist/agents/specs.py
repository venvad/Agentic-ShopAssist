"""Agent definitions: every agent runs the same worker graph, set up by its spec."""

from dataclasses import dataclass

from shopassist.agents.state import AgentName
from shopassist.agents.tools.cart_tools import add_to_cart, get_cart, remove_from_cart
from shopassist.agents.tools.catalog_tools import (
    get_product_details,
    search_products,
    search_reviews,
)
from shopassist.agents.tools.inventory_tools import check_availability, reserve_items
from shopassist.agents.tools.registry import ToolDef


@dataclass(frozen=True, slots=True)
class AgentSpec:
    name: AgentName
    prompt: str  # a file in agents/prompts/ without its extension, e.g. "qna.v4"
    tools: tuple[ToolDef, ...]
    max_steps: int  # rounds of tool calls before the worker must report its result


SPECS: dict[AgentName, AgentSpec] = {
    "qna": AgentSpec(
        name="qna",
        prompt="qna.v4",
        # Each product search costs a Cohere rerank; a question the catalog can't answer
        # otherwise keeps searching (docs/perf.md).
        tools=(
            ToolDef(search_products, "Searching the catalog", parallel=True, max_calls=3),
            ToolDef(search_reviews, "Reading reviews", parallel=True),
            ToolDef(get_product_details, "Reading product details", parallel=True),
            ToolDef(check_availability, "Checking warehouse stock", parallel=True),
        ),
        max_steps=5,
    ),
    "cart": AgentSpec(
        name="cart",
        prompt="cart.v2",
        tools=(
            ToolDef(get_cart, "Checking the cart"),
            ToolDef(add_to_cart, "Adding to the cart", approval_label="Add to cart"),
            ToolDef(remove_from_cart, "Removing from the cart"),
            ToolDef(reserve_items, "Reserving stock", approval_label="Reserve"),
        ),
        max_steps=4,
    ),
}
