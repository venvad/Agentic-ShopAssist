"""Server-sent events: the wire format, and holding the thread's lease while a turn streams."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from uuid import UUID

import anyio
import structlog
from fastapi.responses import StreamingResponse

from shopassist.agents.events import ErrorEvent, Heartbeat, StreamEvent
from shopassist.services.thread_service import ThreadService

log = structlog.get_logger()


def encode(event: StreamEvent) -> str:
    return f"event: {event.type}\ndata: {event.model_dump_json()}\n\n"


def event_stream(
    events: AsyncGenerator[StreamEvent],
    threads: ThreadService,
    thread_id: UUID,
    lease_id: UUID,
) -> StreamingResponse:
    """Stream a turn's events while holding the thread's run lease, which the caller acquired.

    Every heartbeat renews the lease; if that fails the stream ends with an `error` event,
    because another request may now own the thread. The lease is released however the stream
    ends, including when the client disconnects and the response is cancelled.
    """

    async def body() -> AsyncIterator[str]:
        try:
            async with aclosing(events):
                async for event in events:
                    if isinstance(event, Heartbeat) and not await _renew(
                        threads, thread_id, lease_id
                    ):
                        yield encode(_lease_lost(event))
                        return
                    yield encode(event)
        finally:
            # Shielded: after a client disconnect Starlette cancels every await in this task,
            # and the release must still reach the database.
            with anyio.CancelScope(shield=True):
                await threads.release_lease(thread_id, lease_id)

    return StreamingResponse(
        body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


async def _renew(threads: ThreadService, thread_id: UUID, lease_id: UUID) -> bool:
    """Renew the lease; False if it was lost, or the renewal failed and it may have been."""
    try:
        if await threads.renew_lease(thread_id, lease_id):
            return True
        log.warning("thread.lease_lost", thread_id=str(thread_id))
    except Exception:  # the stream still ends with an event the client understands
        log.exception("thread.lease_renewal_failed", thread_id=str(thread_id))
    return False


def _lease_lost(heartbeat: Heartbeat) -> ErrorEvent:
    """Sent in place of the heartbeat whose renewal failed, so it takes over its number."""
    return ErrorEvent(
        seq=heartbeat.seq,
        turn_id=heartbeat.turn_id,
        code="internal",
        message="This turn was interrupted. Please try again.",
        retryable=True,
    )
