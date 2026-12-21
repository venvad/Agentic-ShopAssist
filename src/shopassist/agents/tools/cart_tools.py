"""Cart tools. Docstrings and field descriptions are prompts."""

from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from pydantic import BaseModel, Field

from shopassist.agents.context import RequestContext
from shopassist.agents.tools.registry import ItemArgs, ItemsArgs, ToolArtifact
from shopassist.domain.models import Cart, LineItem


class AddToCartArgs(ItemsArgs):
    # Filled in by LangChain from the model's tool call; the model never sees it.
    tool_call_id: Annotated[str, InjectedToolCallId]


class RemoveFromCartArgs(BaseModel):
    asin: str = Field(min_length=1, description="ASIN of the product to remove.")
    quantity: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="How many units to remove; omit it to remove the product entirely.",
    )


@tool(response_format="content_and_artifact")
async def get_cart(config: RunnableConfig) -> tuple[str, ToolArtifact]:
    """Show the shopper's cart: each product with its quantity and unit price, and the total.

    Example: get_cart()
    """
    context = RequestContext.from_config(config)
    return _format_cart(await context.carts.get(context.user_id))


@tool(args_schema=AddToCartArgs, response_format="content_and_artifact")
async def add_to_cart(
    items: list[ItemArgs], tool_call_id: str, config: RunnableConfig
) -> tuple[str, ToolArtifact]:
    """Add products to the shopper's cart. The shopper is asked to approve this first.

    Adding a product that is already in the cart increases its quantity. It fails with
    insufficient_stock when the warehouses have fewer units available than the cart would hold.

    Example: add_to_cart(items=[{"asin": "B0EXAMPLE1", "quantity": 2}])
    """
    context = RequestContext.from_config(config)
    # The same tool call always maps to the same key, so a replayed call adds nothing twice.
    key = f"{context.thread_id}:{tool_call_id}"
    lines = [LineItem(item.asin, item.quantity) for item in items]
    return _format_cart(await context.carts.add(context.user_id, lines, idempotency_key=key))


@tool(args_schema=RemoveFromCartArgs, response_format="content_and_artifact")
async def remove_from_cart(
    asin: str, config: RunnableConfig, quantity: int | None = None
) -> tuple[str, ToolArtifact]:
    """Remove some units of a product from the shopper's cart, or the product entirely.

    Removing as many units as the cart holds, or more, removes the product.

    Example: remove_from_cart(asin="B0EXAMPLE1", quantity=1)
    """
    context = RequestContext.from_config(config)
    return _format_cart(await context.carts.remove(context.user_id, asin, quantity))


def _format_cart(cart: Cart) -> tuple[str, ToolArtifact]:
    """`[asin] title × qty @ $price` per line, then the total."""
    if not cart.items:
        return "The cart is empty.", {"asins": []}
    lines = [
        f"[{item.asin}] {item.title} × {item.quantity} @ ${item.unit_price:.2f}"
        for item in cart.items
    ]
    lines.append(f"Total: ${cart.total:.2f}")
    return "\n".join(lines), {"asins": [item.asin for item in cart.items]}
