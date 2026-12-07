"""Rating an answer: `POST /v1/feedback` (spec §11, §12)."""

import dataclasses
from uuid import UUID, uuid4

from tests.api.conftest import Api, MakeApi


class Recorded:
    def __init__(self) -> None:
        self.calls: list[tuple[UUID, int | None, str | None]] = []

    async def __call__(self, trace_id: UUID, score: int | None, comment: str | None) -> None:
        self.calls.append((trace_id, score, comment))


async def _api_recording_feedback(make_api: MakeApi) -> tuple[Api, Recorded]:
    api = await make_api()
    recorded = Recorded()
    api.app.state.deps = dataclasses.replace(api.app.state.deps, record_feedback=recorded)
    return api, recorded


async def test_a_rating_is_accepted_and_sent_to_the_trace(make_api: MakeApi) -> None:
    api, recorded = await _api_recording_feedback(make_api)
    trace_id = uuid4()

    response = await api.client.post(
        "/v1/feedback",
        json={"trace_id": str(trace_id), "score": 0, "comment": "  Too long  "},
        headers=api.headers(),
    )

    assert response.status_code == 202
    assert recorded.calls == [(trace_id, 0, "Too long")]


async def test_feedback_needs_a_score_or_a_comment(make_api: MakeApi) -> None:
    api, recorded = await _api_recording_feedback(make_api)
    body = {"trace_id": str(uuid4())}

    empty = await api.client.post("/v1/feedback", json=body, headers=api.headers())
    blank = await api.client.post(
        "/v1/feedback", json={**body, "comment": "   "}, headers=api.headers()
    )
    bad_score = await api.client.post(
        "/v1/feedback", json={**body, "score": 5}, headers=api.headers()
    )

    assert [r.status_code for r in (empty, blank, bad_score)] == [422, 422, 422]
    assert recorded.calls == []


async def test_feedback_needs_a_signed_in_user(make_api: MakeApi) -> None:
    api, recorded = await _api_recording_feedback(make_api)

    response = await api.client.post("/v1/feedback", json={"trace_id": str(uuid4()), "score": 1})

    assert response.status_code == 401
    assert recorded.calls == []


async def test_without_langsmith_feedback_is_accepted_and_dropped(make_api: MakeApi) -> None:
    api = await make_api()  # the test settings have no LANGSMITH_API_KEY
    assert api.app.state.deps.record_feedback is None

    response = await api.client.post(
        "/v1/feedback", json={"trace_id": str(uuid4()), "score": 1}, headers=api.headers()
    )

    assert response.status_code == 202
