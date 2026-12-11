"""Registry entries for LLM tools, and running a model's tool call."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import TypedDict

import structlog
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError, field_validator

from shopassist.domain.errors import DomainError
from shopassist.domain.models import LineItem, quantities

log = structlog.get_logger()


class ToolArtifact(TypedDict):
    """What every tool returns next to its text: the ASINs it showed the model, best first."""

    asins: list[str]


class ItemArgs(BaseModel):
    asin: str = Field(min_length=1, description="The product's ASIN.")
    quantity: int = Field(ge=1, le=20, description="How many units, 1-20.")


class ItemsArgs(BaseModel):
    """The arguments of every tool that needs approval: what the shopper is asked to approve."""

    items: list[ItemArgs] = Field(min_length=1, max_length=10, description="Products and units.")

    @field_validator("items")
    @classmethod
    def merge_duplicates(cls, items: list[ItemArgs]) -> list[ItemArgs]:
        totals = quantities(LineItem(i.asin, i.quantity) for i in items)
        return [ItemArgs(asin=asin, quantity=qty) for asin, qty in totals.items()]


# Checkpointed before execution so retries use the same key and prices.
type Approval = tuple[str, dict[str, Decimal | None]]


@dataclass(frozen=True, slots=True)
class ToolDef:
    """A tool an agent may call. `requires_approval` is the only source of approval policy."""

    tool: BaseTool
    requires_approval: bool = False
    # Calls allowed per worker run; later calls get an ERROR[call_limit] observation instead.
    max_calls: int | None = None

    def __post_init__(self) -> None:
        # The limit is checked after the approval gate, so a capped gated tool could ask the
        # shopper to approve a call and then refuse it.
        if self.requires_approval and self.max_calls is not None:
            msg = f"{self.name}: a tool that needs approval can't have max_calls"
            raise ValueError(msg)

    @property
    def name(self) -> str:
        return self.tool.name


async def run_tool(
    tools: Mapping[str, ToolDef],
    call: ToolCall,
    config: RunnableConfig,
    *,
    approval: Approval | None = None,
) -> ToolMessage:
    """Run one tool call and return its observation.

    Failures become `ERROR[<code>]: <message>` observations instead of exceptions, so the model
    can correct itself (for example after bad arguments) and the turn carries on.
    """
    tool_def = tools.get(call["name"])
    if tool_def is None:
        return tool_error(call, "unknown_tool", f"there is no tool named {call['name']!r}")
    if tool_def.requires_approval:
        if approval is None:
            return tool_error(call, "approval_required", "This action needs approval.")
        config = {
            **config,
            "configurable": {**config.get("configurable", {}), "approval": approval},
        }
    try:
        message: ToolMessage = await tool_def.tool.ainvoke(call, config)
    except ValidationError as exc:
        return tool_error(call, "invalid_arguments", describe_validation_error(exc))
    except DomainError as exc:
        return tool_error(call, exc.code, str(exc))
    # Any other failure must reach the model as an observation, not end the turn.
    except Exception:
        log.exception("tool.failed", tool=call["name"])
        return tool_error(call, "internal", "tool failed")
    return message


def tool_error(call: ToolCall, code: str, message: str) -> ToolMessage:
    artifact: ToolArtifact = {"asins": []}
    return ToolMessage(
        content=f"ERROR[{code}]: {message}",
        tool_call_id=call["id"] or "",
        name=call["name"],
        artifact=artifact,
        status="error",
    )


def describe_validation_error(exc: ValidationError) -> str:
    """`field: reason` for each error, joined with `; `, so the model can fix its arguments."""
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
