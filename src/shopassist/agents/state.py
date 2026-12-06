"""Graph state, and the result a worker reports to the coordinator (spec §10.2)."""

from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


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


class WorkerState(BaseModel):
    task: str
    # Not `messages`: a worker's messages must never merge into the parent's conversation.
    scratchpad: Annotated[list[AnyMessage], add_messages] = []
    steps: int = 0
    retrieved_asins: list[str] = []  # every ASIN a tool returned in this run, first seen first
    result: WorkerResult | None = None
