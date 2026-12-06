"""What a turn streams to the client (spec §11). The UI validates against these models too."""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from shopassist.agents.approval import ProposedAction
from shopassist.agents.state import AgentName
from shopassist.domain.models import Cart, Product

type ErrorCode = Literal["llm_unavailable", "turn_timeout", "internal"]
type StepStatus = Literal["started", "finished"]


class ProductCard(BaseModel):
    asin: str
    title: str
    price: Decimal | None  # None: the product can't be bought
    image_url: str | None
    avg_rating: float | None

    @classmethod
    def from_product(cls, product: Product) -> ProductCard:
        return cls(
            asin=product.asin,
            title=product.title,
            price=product.price,
            image_url=product.image_url,
            avg_rating=product.avg_rating,
        )


class CartLine(BaseModel):
    asin: str
    title: str
    quantity: int
    unit_price: Decimal


class CartView(BaseModel):
    items: list[CartLine]
    total: Decimal

    @classmethod
    def from_cart(cls, cart: Cart) -> CartView:
        lines = [
            CartLine(asin=i.asin, title=i.title, quantity=i.quantity, unit_price=i.unit_price)
            for i in cart.items
        ]
        return cls(items=lines, total=cart.total)


class ChatMessage(BaseModel):
    """A message of the conversation as the shopper saw it: theirs, or a final answer."""

    role: Literal["user", "assistant"]
    text: str


class PendingApproval(BaseModel):
    """The actions a paused turn waits on; answer them at `.../approvals/{interrupt_id}`."""

    interrupt_id: str
    turn_id: str  # the paused turn, which the answer continues
    actions: list[ProposedAction]


class StreamEvent(BaseModel):
    type: str  # each event narrows it to its own name, e.g. "turn.started"
    seq: int  # 1, 2, 3 … within one stream
    turn_id: str


class TurnStarted(StreamEvent):
    type: Literal["turn.started"] = "turn.started"
    trace_id: str


class AgentStep(StreamEvent):
    type: Literal["agent.step"] = "agent.step"
    agent: AgentName
    status: StepStatus


class ToolCalled(StreamEvent):
    type: Literal["tool.call"] = "tool.call"
    agent: AgentName
    tool: str
    summary: str  # what the agent is doing, never the raw arguments


class ApprovalRequired(StreamEvent):
    type: Literal["approval.required"] = "approval.required"
    interrupt_id: str
    actions: list[ProposedAction]


class AnswerCompleted(StreamEvent):
    type: Literal["answer.completed"] = "answer.completed"
    answer: str
    products: list[ProductCard]
    cart: CartView


class ErrorEvent(StreamEvent):
    type: Literal["error"] = "error"
    code: ErrorCode
    message: str
    retryable: bool


class Heartbeat(StreamEvent):
    type: Literal["heartbeat"] = "heartbeat"


Event = Annotated[
    TurnStarted
    | AgentStep
    | ToolCalled
    | ApprovalRequired
    | AnswerCompleted
    | ErrorEvent
    | Heartbeat,
    Field(discriminator="type"),
]
