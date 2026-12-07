"""LangSmith: the client behind tracing and shopper feedback (spec §12)."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal
from uuid import UUID

import structlog
from langsmith import Client

from shopassist.config import Settings

log = structlog.get_logger()


@asynccontextmanager
async def create_client(settings: Settings) -> AsyncIterator[Client | None]:
    """A LangSmith client when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` is set, else None.

    The client sends runs and feedback from a background thread; leaving the block waits until
    they're delivered, so the last turns before a shutdown aren't lost.
    """
    key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""
    if not (settings.langsmith_tracing and key):
        yield None
        return
    client = Client(api_key=key)
    try:
        yield client
    finally:
        await asyncio.to_thread(client.flush)


async def record_feedback(
    client: Client,
    project_name: str,
    trace_id: UUID,
    score: Literal[0, 1] | None,
    comment: str | None,
) -> None:
    """Attach a shopper's thumbs up (1) or down (0) and comment to the turn's trace.

    `trace_id` is the turn's root run, so it names both the run and the trace. LangSmith also
    wants the run's project ID with the feedback, which costs one lookup by name.

    Runs as a background task after the 202 is sent, so no caller is left to raise to: a
    failure is logged here, or it would reach Uvicorn as a bare ASGI traceback.
    """
    key = "thumbs" if score is not None else "comment"

    def send() -> None:
        project = client.read_project(project_name=project_name)
        client.create_feedback(
            trace_id, key, score=score, comment=comment, trace_id=trace_id, session_id=project.id
        )

    try:
        await asyncio.to_thread(send)
    except Exception:
        log.exception("feedback.failed", trace_id=str(trace_id), key=key)
