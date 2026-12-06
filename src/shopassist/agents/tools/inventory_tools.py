"""Stock and reservation tools (spec §10.5). Docstrings and field descriptions are prompts."""

from datetime import UTC
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from pydantic import BaseModel, Field

from shopassist.agents.context import RequestContext
from shopassist.agents.tools.registry import ItemArgs, ItemsArgs, ToolArtifact
from shopassist.domain.models import LineItem


class CheckAvailabilityArgs(BaseModel):
    asins: list[str] = Field(
        min_length=1, max_length=10, description="ASINs of the products to check."
    )


class ReserveItemsArgs(ItemsArgs):
    # Filled in by LangChain from the model's tool call; the model never sees it.
    tool_call_id: Annotated[str, InjectedToolCallId]


@tool(args_schema=CheckAvailabilityArgs, response_format="content_and_artifact")
async def check_availability(asins: list[str], config: RunnableConfig) -> tuple[str, ToolArtifact]:
    """Check how many units of each product are available in each warehouse.

    Example: check_availability(asins=["B0EXAMPLE1", "B0EXAMPLE2"])
    """
    stock = await RequestContext.from_config(config).inventory.check_availability(asins)
    lines = []
    for asin in dict.fromkeys(asins):
        by_warehouse = stock.get(asin)
        if by_warehouse is None:
            lines.append(f"[{asin}] not stocked")
            continue
        counts = ", ".join(f"{w} {units}" for w, units in sorted(by_warehouse.items()))
        lines.append(f"[{asin}] {counts} (total {sum(by_warehouse.values())})")
    return "\n".join(lines), {"asins": [asin for asin in dict.fromkeys(asins) if asin in stock]}


@tool(args_schema=ReserveItemsArgs, response_format="content_and_artifact")
async def reserve_items(
    items: list[ItemArgs], tool_call_id: str, config: RunnableConfig
) -> tuple[str, ToolArtifact]:
    """Reserve units for the shopper for 30 minutes. The shopper is asked to approve this first.

    Every product is reserved, or none is. Stock may come from several warehouses.

    Example: reserve_items(items=[{"asin": "B0EXAMPLE1", "quantity": 2}])
    """
    context = RequestContext.from_config(config)
    # The same tool call always maps to the same key, so a replayed call reserves nothing twice.
    key = f"{context.thread_id}:{tool_call_id}"
    lines = [LineItem(item.asin, item.quantity) for item in items]
    reservations = await context.inventory.reserve(context.user_id, key, lines)
    text = "\n".join(
        f"[{r.asin}] {r.quantity} reserved at {r.warehouse_id} "
        f"until {r.expires_at.astimezone(UTC):%Y-%m-%d %H:%M} UTC"
        for r in reservations
    )
    return text, {"asins": list(dict.fromkeys(r.asin for r in reservations))}
