"""Conversations: create one, read its state, and send it a message (spec §11)."""

from uuid import UUID

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from shopassist.api.auth import CurrentUser
from shopassist.api.deps import Deps
from shopassist.api.schemas import MessageRequest, ThreadCreated, ThreadView
from shopassist.api.sse import event_stream

router = APIRouter(prefix="/v1/threads", tags=["threads"])


@router.post("", status_code=201)
async def create_thread(user: CurrentUser, deps: Deps) -> ThreadCreated:
    thread = await deps.threads.create(user)
    return ThreadCreated(thread_id=thread.id)


@router.get("/{thread_id}")
async def get_thread(thread_id: UUID, user: CurrentUser, deps: Deps) -> ThreadView:
    """The thread's conversation, with the approval its last turn is waiting on, if any."""
    thread = await deps.threads.get(user, thread_id)
    structlog.contextvars.bind_contextvars(thread_id=str(thread_id))
    messages, pending = await deps.runner.thread_state(deps.request_context(user, thread_id))
    return ThreadView(
        thread_id=thread.id,
        messages=messages,
        pending_approval=pending,
        last_active_at=thread.last_active_at,
    )


@router.post("/{thread_id}/messages")
async def send_message(
    thread_id: UUID, body: MessageRequest, user: CurrentUser, deps: Deps
) -> StreamingResponse:
    """Answer a message as a stream of server-sent events, ending in `answer.completed`,
    `approval.required` or `error`.
    """
    max_chars = deps.settings.limits.max_message_chars
    if len(body.text) > max_chars:
        raise HTTPException(422, f"text: at most {max_chars} characters")
    # Checked in this order, and the lease last, so a rejected request never holds it.
    thread = await deps.threads.get(user, thread_id)
    structlog.contextvars.bind_contextvars(thread_id=str(thread_id))
    await deps.threads.count_turn(user)
    lease_id = await deps.threads.acquire_lease(thread)
    events = deps.runner.run_turn(deps.request_context(user, thread_id), body.text)
    return event_stream(events, deps.threads, thread_id, lease_id)
