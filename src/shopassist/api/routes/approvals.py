"""`POST /v1/threads/{id}/approvals/{interrupt_id}`: the shopper's decisions on a paused turn."""

from uuid import UUID

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from shopassist.api.auth import CurrentUser
from shopassist.api.deps import Deps
from shopassist.api.schemas import DecisionsRequest
from shopassist.api.sse import event_stream
from shopassist.domain.errors import ApprovalStale

router = APIRouter(prefix="/v1/threads", tags=["approvals"])


@router.post("/{thread_id}/approvals/{interrupt_id}")
async def decide(
    thread_id: UUID, interrupt_id: str, body: DecisionsRequest, user: CurrentUser, deps: Deps
) -> StreamingResponse:
    """Approve or reject every proposed action, then stream the rest of the turn."""
    # Checked in this order, and the lease last, so a rejected request never holds it.
    thread = await deps.threads.get(user, thread_id)
    structlog.contextvars.bind_contextvars(thread_id=str(thread_id))
    context = deps.request_context(user, thread_id)
    pending = await deps.runner.pending_approval(context)
    if pending is None or pending.interrupt_id != interrupt_id:
        msg = "this approval was already answered or has been replaced"
        raise ApprovalStale(msg)
    decisions = body.by_action_id()
    if decisions.keys() != {action.action_id for action in pending.actions}:
        raise HTTPException(422, "decisions must answer every proposed action, and only those")
    # Not counted against the turn limit: only a counted message can start the turn that asks
    # for approval, and the turn's step caps and token budget hold across its approvals.
    lease_id = await deps.threads.acquire_lease(thread)
    return event_stream(
        deps.runner.resume(context, pending, decisions), deps.threads, thread_id, lease_id
    )
