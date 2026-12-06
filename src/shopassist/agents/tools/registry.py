"""Registry entries for LLM tools, and running a model's tool call (spec §10.5)."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

import structlog
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import ValidationError

log = structlog.get_logger()


class ToolArtifact(TypedDict):
    """What every tool returns next to its text: the ASINs it showed the model, best first."""

    asins: list[str]


@dataclass(frozen=True, slots=True)
class ToolDef:
    """A tool an agent may call. `requires_approval` is the only source of approval policy."""

    tool: BaseTool
    requires_approval: bool = False

    @property
    def name(self) -> str:
        return self.tool.name


async def run_tool(
    tools: Mapping[str, ToolDef], call: ToolCall, config: RunnableConfig
) -> ToolMessage:
    """Run one tool call and return its observation.

    Failures become `ERROR[<code>]: <message>` observations instead of exceptions, so the model
    can correct itself (for example after bad arguments) and the turn carries on.
    """
    tool_def = tools.get(call["name"])
    if tool_def is None:
        return _error_message(call, "unknown_tool", f"there is no tool named {call['name']!r}")
    try:
        message: ToolMessage = await tool_def.tool.ainvoke(call, config)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return _error_message(call, "invalid_arguments", details)
    # Any other failure must reach the model as an observation, not end the turn.
    except Exception:
        log.exception("tool.failed", tool=call["name"])
        return _error_message(call, "internal", "tool failed")
    return message


def _error_message(call: ToolCall, code: str, message: str) -> ToolMessage:
    artifact: ToolArtifact = {"asins": []}
    return ToolMessage(
        content=f"ERROR[{code}]: {message}",
        tool_call_id=call["id"] or "",
        name=call["name"],
        artifact=artifact,
        status="error",
    )
