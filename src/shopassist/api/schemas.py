"""Request and response bodies of the HTTP API."""

from datetime import datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, Field, StringConstraints, model_validator

from shopassist.agents.approval import Decision
from shopassist.agents.events import ChatMessage, PendingApproval


class TokenRequest(BaseModel):
    username: str = Field(pattern=r"^[a-z0-9_-]{3,32}$")
    password: str = Field(min_length=8, max_length=128)
    access_code: str = Field(max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    expires_in: int  # seconds
    feedback_enabled: bool


class ThreadCreated(BaseModel):
    thread_id: UUID


class ThreadView(BaseModel):
    thread_id: UUID
    messages: list[ChatMessage]
    pending_approval: PendingApproval | None
    last_active_at: datetime


class MessageRequest(BaseModel):
    # Stripped, so a message of only spaces is rejected. Max length: LIMITS__MAX_MESSAGE_CHARS.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ActionDecision(BaseModel):
    action_id: str
    approved: bool
    comment: str | None = Field(default=None, max_length=2000)


def _unique_actions(decisions: list[ActionDecision]) -> list[ActionDecision]:
    if len({d.action_id for d in decisions}) != len(decisions):
        msg = "each action_id may appear only once"
        raise ValueError(msg)
    return decisions


class DecisionsRequest(BaseModel):
    decisions: Annotated[list[ActionDecision], AfterValidator(_unique_actions)] = Field(
        min_length=1
    )

    def by_action_id(self) -> dict[str, Decision]:
        return {
            d.action_id: Decision(approved=d.approved, comment=d.comment) for d in self.decisions
        }


type FeedbackComment = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class FeedbackRequest(BaseModel):
    trace_id: UUID  # from the turn's `turn.started` event
    score: Literal[0, 1] | None = None  # 1 thumbs up, 0 thumbs down
    comment: FeedbackComment | None = None

    @model_validator(mode="after")
    def _score_or_comment(self) -> Self:
        if self.score is None and self.comment is None:
            msg = "send a score, a comment or both"
            raise ValueError(msg)
        return self
