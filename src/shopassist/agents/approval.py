"""The approval gate: the shopper approves every `requires_approval` tool call first.

Every gated tool takes `ItemsArgs`, so a request can always say which products and how many.
"""

from collections.abc import Mapping, Sequence

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import BaseModel, TypeAdapter, ValidationError

from shopassist.agents.context import RequestContext
from shopassist.agents.events import ProposedAction
from shopassist.agents.tools.registry import (
    ItemsArgs,
    ToolDef,
    describe_validation_error,
    tool_error,
)
from shopassist.domain.models import Product


class ApprovalRequest(BaseModel):
    actions: list[ProposedAction]


class Decision(BaseModel):
    approved: bool
    comment: str | None = None


_DECISIONS = TypeAdapter(dict[str, Decision])  # {action_id: decision}


async def preflight_gated_calls(
    tools: Mapping[str, ToolDef], calls: Sequence[ToolCall], config: RunnableConfig
) -> list[ToolMessage]:
    """Reject gated calls that can't run before the approval node checkpoints and interrupts.

    Runs in its own checkpointed node before `approval_gate` so a concurrent cart change while
    the shopper is deciding can't shrink `request.actions` on resume and break `read_decisions`.
    """
    invalid: list[ToolMessage] = []
    reserves: list[tuple[ToolCall, ItemsArgs]] = []
    for call in calls:
        tool_def = tools.get(call["name"])
        if tool_def is None or not tool_def.requires_approval:
            continue
        try:
            args = ItemsArgs.model_validate(call["args"])
        except ValidationError as exc:
            invalid.append(tool_error(call, "invalid_arguments", describe_validation_error(exc)))
            continue
        if call["name"] == "reserve_items":
            reserves.append((call, args))
    if not reserves:
        return invalid

    context = RequestContext.from_config(config)
    in_cart = {
        item.asin: item.quantity for item in (await context.carts.get(context.user_id)).items
    }
    for call, args in reserves:
        missing = [
            f"{item.asin}: requested {item.quantity}, in cart {in_cart.get(item.asin, 0)}"
            for item in args.items
            if in_cart.get(item.asin, 0) < item.quantity
        ]
        if missing:
            invalid.append(tool_error(call, "not_in_cart", "; ".join(missing)))
    return invalid


async def request_approval(
    tools: Mapping[str, ToolDef], calls: Sequence[ToolCall], config: RunnableConfig
) -> list[ToolMessage]:
    """Ask the shopper to approve the gated calls among `calls`, pausing the run with
    `interrupt()` until they decide.

    Returns an observation for every gated call that must not run: rejected by the shopper,
    or with arguments that don't validate. Every other call is left to run.

    On resume LangGraph runs the calling node again from the top, so nothing before
    `interrupt()` may depend on mutable cart state; reading the catalog twice is harmless.
    """
    invalid: list[ToolMessage] = []
    proposed: list[tuple[ToolCall, ItemsArgs]] = []
    for call in calls:
        tool_def = tools.get(call["name"])
        if tool_def is None or not tool_def.requires_approval:
            continue
        try:
            proposed.append((call, ItemsArgs.model_validate(call["args"])))
        except ValidationError as exc:
            # Never ask the shopper to approve a call that can't run.
            invalid.append(tool_error(call, "invalid_arguments", describe_validation_error(exc)))
    if not proposed:
        return invalid

    asins = [item.asin for _, args in proposed for item in args.items]
    products = await RequestContext.from_config(config).catalog.get_many(asins)
    request = ApprovalRequest(
        actions=[
            ProposedAction(
                action_id=call["id"] or "",
                tool=call["name"],
                args=args.model_dump(),
                description=describe_action(tools[call["name"]], args, products),
            )
            for call, args in proposed
        ]
    )
    decisions = read_decisions(interrupt(request.model_dump()), request)
    rejections = [
        ToolMessage(
            content=f"User rejected this action. Comment: {decision.comment or 'none'}",
            tool_call_id=action.action_id,
            name=action.tool,
        )
        for action in request.actions
        if not (decision := decisions[action.action_id]).approved
    ]
    return [*invalid, *rejections]


def describe_action(tool: ToolDef, args: ItemsArgs, products: Mapping[str, Product]) -> str:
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
    return f"{tool.approval_label}: {'; '.join(parts)}"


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
