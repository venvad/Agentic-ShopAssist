"""The approval gate: the shopper approves every `requires_approval` tool call first.

Every gated tool takes `ItemsArgs`, so a request can always say which products and how many.
"""

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID, uuid4, uuid5

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from shopassist.agents.context import RequestContext
from shopassist.agents.tools.registry import (
    Approval,
    ItemsArgs,
    ToolDef,
    describe_validation_error,
    tool_error,
)
from shopassist.domain.models import Product

ACTION_VERBS = {"add_to_cart": "Add to cart", "reserve_items": "Reserve"}


class ProposedAction(BaseModel):
    action_id: str  # the tool call's ID
    tool: str
    args: dict[str, Any]  # validated arguments with duplicate products merged
    description: str  # what the shopper reads, e.g. "Add to cart: 2 × Voltix Buds ($49.99 each)"


class ApprovalRequest(BaseModel):
    actions: list[ProposedAction]
    # Persisted before the pause so even a replay of the resume uses the same keys.
    request_id: UUID = Field(default_factory=uuid4)


class Decision(BaseModel):
    approved: bool
    comment: str | None = None


_DECISIONS = TypeAdapter(dict[str, Decision])  # {action_id: decision}


async def request_approval(
    tools: Mapping[str, ToolDef],
    calls: Sequence[ToolCall],
    config: RunnableConfig,
    pending: ApprovalRequest | None,
) -> dict[str, object]:
    """Checkpoint the proposal before interrupting. A changed quote gets a new interrupt."""
    observations: list[ToolMessage] = []
    if pending:
        decisions = read_decisions(interrupt(pending.model_dump(include={"actions"})), pending)
        observations = [
            ToolMessage(
                content=f"User rejected this action. Comment: {decision.comment or 'none'}",
                tool_call_id=action.action_id,
                name=action.tool,
            )
            for action in pending.actions
            if not (decision := decisions[action.action_id]).approved
        ]
        calls = [c for c in calls if c["id"] in decisions and decisions[c["id"]].approved]

    proposed: dict[str, tuple[str, ItemsArgs]] = {}
    for call in calls:
        tool_def = tools.get(call["name"])
        if tool_def is None or not tool_def.requires_approval:
            continue
        try:
            proposed[call["id"] or ""] = (call["name"], ItemsArgs.model_validate(call["args"]))
        except ValidationError as exc:
            observations.append(
                tool_error(call, "invalid_arguments", describe_validation_error(exc))
            )

    approved: dict[str, Approval] = {}
    refresh = None
    if proposed:
        asins = [item.asin for _, args in proposed.values() for item in args.items]
        products = await RequestContext.from_config(config).catalog.get_many(asins)
        actions = [
            ProposedAction(
                action_id=key,
                tool=name,
                args=args.model_dump(),
                description=describe_action(name, args, products),
            )
            for key, (name, args) in proposed.items()
        ]
        if not pending or actions != [a for a in pending.actions if a.action_id in proposed]:
            refresh = ApprovalRequest(actions=actions)
        else:
            for key, (_, args) in proposed.items():
                prices = {
                    i.asin: products[i.asin].price if i.asin in products else None
                    for i in args.items
                }
                approved[key] = (str(uuid5(pending.request_id, key)), prices)
    return {"scratchpad": observations, "pending_approval": refresh, "approved": approved}


def describe_action(tool: str, args: ItemsArgs, products: Mapping[str, Product]) -> str:
    """A line the shopper can approve, with titles and prices from the catalog."""
    parts = []
    for item in args.items:
        product = products.get(item.asin)
        if product is None:
            parts.append(f"{item.quantity} × {item.asin}")
        elif product.price is None:
            parts.append(f"{item.quantity} × {product.title} (price unavailable)")
        else:
            parts.append(f"{item.quantity} × {product.title} (${product.price:.2f} each)")
    return f"{ACTION_VERBS.get(tool, tool)}: {'; '.join(parts)}"


def read_decisions(raw: object, request: ApprovalRequest) -> dict[str, Decision]:
    """Validate the resume value: an exact match for the proposed action IDs.

    The API validates decisions before it resumes a run; this protects the graph from any other
    caller.
    """
    decisions = _DECISIONS.validate_python(raw)
    expected = {a.action_id for a in request.actions}
    missing = expected - decisions.keys()
    if missing:
        msg = f"no decision for actions {sorted(missing)}"
        raise ValueError(msg)
    extra = decisions.keys() - expected
    if extra:
        msg = f"unexpected decision for actions {sorted(extra)}"
        raise ValueError(msg)
    return decisions
