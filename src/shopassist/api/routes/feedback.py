"""`POST /v1/feedback`: a shopper's rating of an answer, attached to the turn's trace."""

import structlog
from fastapi import APIRouter, BackgroundTasks, Response

from shopassist.api.auth import CurrentUser
from shopassist.api.deps import Deps
from shopassist.api.schemas import FeedbackRequest

router = APIRouter(prefix="/v1/feedback", tags=["feedback"])

log = structlog.get_logger()


@router.post("", status_code=202)
async def send_feedback(
    body: FeedbackRequest, user: CurrentUser, deps: Deps, background: BackgroundTasks
) -> Response:
    """Accept the rating and send it to LangSmith after responding.

    The LangSmith client retries for a while when LangSmith is slow, which shouldn't hold up
    the shopper. The trace ID isn't checked against the user: it's a random UUID that only the
    thread's owner received, and feedback changes nothing but the trace's annotations.
    """
    if deps.record_feedback is None:
        log.info("feedback.dropped", reason="tracing is off, so there is no trace to rate")
    else:
        background.add_task(deps.record_feedback, body.trace_id, body.score, body.comment)
    return Response(status_code=202)
