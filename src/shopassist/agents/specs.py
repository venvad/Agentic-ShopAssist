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
    description: str  # shown to the coordinator when it picks an agent
    prompt: str  # a file in agents/prompts/ without its extension, e.g. "qna.v4"
    tools: tuple[ToolDef, ...]
    max_steps: int  # rounds of tool calls before the worker must report its result


SPECS: dict[AgentName, AgentSpec] = {
    "qna": AgentSpec(
        name="qna",
        description=(
            "Answers questions about this store's products from the catalog and reviews, "
            "and checks warehouse stock"
        ),
        prompt="qna.v4",
        # Each product search costs a Cohere rerank; a question the catalog can't answer
        # otherwise keeps searching (docs/perf.md).
        tools=(
            ToolDef(search_products, max_calls=3),
            ToolDef(search_reviews),
            ToolDef(get_product_details),
            ToolDef(check_availability),
        ),
        max_steps=5,
    ),
    "cart": AgentSpec(
        name="cart",
        description="Reads and changes the shopper's own cart, and reserves stock for them",
        prompt="cart.v2",
        tools=(
            ToolDef(get_cart),
            ToolDef(add_to_cart, requires_approval=True),
            ToolDef(remove_from_cart),
            ToolDef(reserve_items, requires_approval=True),
        ),
        max_steps=4,
    ),
}
