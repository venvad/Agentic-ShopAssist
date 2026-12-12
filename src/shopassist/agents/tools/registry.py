"""Registry entries for LLM tools, and running a model's tool call."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import NotRequired, TypedDict

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError, field_validator

from shopassist.domain.errors import Conflict, InsufficientStock, NotFound, NotPurchasable
from shopassist.domain.models import LineItem, quantities


class ToolArtifact(TypedDict):
    """What every tool returns next to its text: the ASINs it showed the model, best first."""

    asins: list[str]
    evidence: NotRequired[list[tuple[str, str]]]


def read_result(
    entries: list[tuple[str, str]], *, empty: str = "", known: Collection[str] | None = None
) -> tuple[str, ToolArtifact]:
    """Keep each entry tied to its ASIN. Missing IDs can be reported but never cited."""
    asins = dict.fromkeys(asin for asin, _ in entries if known is None or asin in known)
    text = "\n".join(entry for _, entry in entries) or empty
    return text, {"asins": list(asins), "evidence": entries}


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
    """A shopper-facing approval label makes the tool subject to the approval gate."""

    tool: BaseTool
    summary: str
    approval_label: str | None = None
    parallel: bool = False
    # Calls allowed per worker run; later calls get an ERROR[call_limit] observation instead.
    max_calls: int | None = None

    def __post_init__(self) -> None:
        # The limit is checked after the approval gate, so a capped gated tool could ask the
        # shopper to approve a call and then refuse it.
        if self.requires_approval and self.max_calls is not None:
            msg = f"{self.name}: a tool that needs approval can't have max_calls"
            raise ValueError(msg)

    @property
    def requires_approval(self) -> bool:
        return self.approval_label is not None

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
    """Return recoverable errors to the model. Unexpected failures end the stream."""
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
    except (Conflict, InsufficientStock, NotFound, NotPurchasable) as exc:
        return tool_error(call, exc.code, str(exc))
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
