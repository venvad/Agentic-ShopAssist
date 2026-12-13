"""Server-sent events: the wire format, and holding the thread's lease while a turn streams."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from uuid import UUID

import anyio
import structlog
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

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
    ends, including when the client disconnects before the body starts or mid-send.
    """
    return _LeasedEventStream(events, threads, thread_id, lease_id)


class _LeasedEventStream(StreamingResponse):
    def __init__(
        self,
        events: AsyncGenerator[StreamEvent],
        threads: ThreadService,
        thread_id: UUID,
        lease_id: UUID,
    ) -> None:
        self._events = events
        self._threads = threads
        self._thread_id = thread_id
        self._lease_id = lease_id
        self._body = self._stream()
        super().__init__(
            self._body,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    async def _stream(self) -> AsyncGenerator[str]:
        async with aclosing(self._events):
            async for event in self._events:
                if isinstance(event, Heartbeat) and not await _renew(
                    self._threads, self._thread_id, self._lease_id
                ):
                    yield encode(_lease_lost(event))
                    return
                yield encode(event)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Shielded: after a client disconnect Starlette cancels every await in this task,
            # and both stopping the runner and releasing the lease must still finish.
            with anyio.CancelScope(shield=True):
                try:
                    await self._body.aclose()
                    await self._events.aclose()
                finally:
                    await self._threads.release_lease(self._thread_id, self._lease_id)


async def _renew(threads: ThreadService, thread_id: UUID, lease_id: UUID) -> bool:
    """Renew the lease; False if it was lost, or the renewal failed and it may have been."""
    try:
        if await threads.renew_lease(thread_id, lease_id):
            return True
        log.warning("thread.lease_lost")
    except Exception:  # the stream still ends with an event the client understands
        log.exception("thread.lease_renewal_failed")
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
