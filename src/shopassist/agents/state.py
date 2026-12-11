"""Graph state, and what the coordinator and workers report."""

from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from shopassist.agents.approval import ApprovalRequest
from shopassist.agents.tools.registry import Approval

AgentName = Literal["qna", "cart"]

PRODUCT_CONTEXT_SIZE = 20


class WorkerResult(BaseModel):
    """Report the outcome of your task. Call this once, when you are finished."""

    status: Literal["done", "needs_user_input", "failed"] = Field(
        description=(
            "done: the task is answered. needs_user_input: the shopper must clarify something "
            "first (say what in the summary). failed: the task can't be done."
        )
    )
    summary: str = Field(
        description="Your answer for the coordinator: product titles, prices and the facts found."
    )
    references: list[str] = Field(
        default=[], description="ASINs of the products the summary is based on."
    )


class Delegate(BaseModel):
    """Hand one task to an agent. Its result comes back to you before you answer the shopper."""

    agent: AgentName = Field(description="The agent that should do the task.")
    task: str = Field(
        min_length=1,
        description=(
            "A short, self-contained instruction, with the exact ASINs and quantities when known, "
            "e.g. 'Add 2 of B0EXAMPLE1 to the cart'."
        ),
    )


class AgentReport(BaseModel):
    """A finished delegation: what the coordinator asked an agent, and what it reported."""

    agent: AgentName
    task: str
    result: WorkerResult
    # Search results about the products the result names, verbatim, when it's `done`.
    evidence: list[str] = []


class WorkerState(BaseModel):
    task: str
    # Not `messages`: a worker's messages must never merge into the parent's conversation.
    scratchpad: Annotated[list[AnyMessage], add_messages] = []
    pending_approval: ApprovalRequest | None = None
    approved: dict[str, Approval] = {}
    steps: int = 0
    tokens_used: int = 0
    retrieved_asins: list[str] = []  # every ASIN a tool returned in this run, first seen first
    retrieved_snippets: list[str] = []  # raw search tool outputs, for evals and traces
    result: WorkerResult | None = None


class TurnContext(BaseModel):
    """Everything that belongs to one user message; replaced whole when the next one arrives."""

    turn_id: str
    coordinator_steps: int = 0
    tokens_used: int = 0
    references: list[str] = []  # verified ASINs for this turn's product cards
    retrieved_contexts: list[str] = []  # raw search snippets, capped by the worker node
    worker_results: list[AgentReport] = []
    pending: Delegate | None = None  # the coordinator's next delegation
    answer: str | None = None  # the coordinator's answer; output_guard writes the final text


def merge_cap_20(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Merge `new` into `old` as the most recent entries, keeping only the latest 20."""
    merged = {key: value for key, value in old.items() if key not in new}
    merged.update(new)
    return dict(list(merged.items())[-PRODUCT_CONTEXT_SIZE:])


class ParentState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages]  # user messages and final answers only
    # Products shown in this thread, {asin: "title ($price)"}, so follow-ups can name them.
    product_context: Annotated[dict[str, str], merge_cap_20] = {}
    turn: TurnContext  # no reducer: every new user message replaces it
