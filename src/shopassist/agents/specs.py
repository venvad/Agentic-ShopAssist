"""Agent definitions: every agent runs the same worker graph, set up by its spec (§10.3)."""

from dataclasses import dataclass
from typing import Literal

from shopassist.agents.tools.catalog_tools import search_products, search_reviews
from shopassist.agents.tools.registry import ToolDef

AgentName = Literal["qna"]


@dataclass(frozen=True, slots=True)
class AgentSpec:
    name: AgentName
    description: str  # shown to the coordinator when it picks an agent
    prompt: str  # a file in agents/prompts/ without its extension, e.g. "qna.v1"
    tools: tuple[ToolDef, ...]
    max_steps: int  # rounds of tool calls before the worker must report its result
    model_group: str = "agent-default"  # Tier 1; "agent-smart" only after a failed eval gate


SPECS: dict[AgentName, AgentSpec] = {
    "qna": AgentSpec(
        name="qna",
        description="Answers product questions using the catalog and reviews",
        prompt="qna.v1",
        tools=(ToolDef(search_products), ToolDef(search_reviews)),
        max_steps=5,
    ),
}
