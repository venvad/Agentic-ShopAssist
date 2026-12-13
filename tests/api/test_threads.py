"""Threads, the message stream, ownership, the run lease and turn limits."""

import asyncio
import json
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from shopassist.agents import runner as runner_module
from shopassist.config import LimitsSettings
from shopassist.infra.repositories.threads import ThreadRepository
from shopassist.services.thread_service import LEASE_TTL, ThreadService
from tests.api.conftest import Api, MakeApi, events
from tests.fakes.llm import SlowChatModel


async def test_a_message_streams_from_turn_started_to_answer_completed(
    make_api: MakeApi,
) -> None:
    api = await make_api(coordinator=[AIMessage("Hello! What are you shopping for?")])
    thread_id = await api.new_thread()

    response = await api.send(thread_id, "Hi")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    stream = events(response)
    assert [e["type"] for e in stream] == ["turn.started", "answer.completed"]
    assert stream[-1]["answer"] == "Hello! What are you shopping for?"
    assert stream[-1]["cart"] == {"items": [], "total": "0", "reservations": []}
    assert await api.lease_owner(thread_id) is None  # released when the stream ended


async def test_the_thread_remembers_the_conversation(make_api: MakeApi) -> None:
    api = await make_api(coordinator=[AIMessage("First."), AIMessage("Second.")])
    thread_id = await api.new_thread()

    await api.send(thread_id, "One")
    await api.send(thread_id, "Two")

    second_call = api.coordinator.sent[1]
    assert [m.content for m in second_call[2:]] == ["One", "First.", "Two"]


async def test_unknown_and_other_users_threads_are_404_even_when_free(make_api: MakeApi) -> None:
    api = await make_api()
    bobs_thread = await api.new_thread(user="bob")

    for thread_id in (bobs_thread, str(uuid4())):
        sent = await api.send(thread_id, "Hi")
        read = await api.client.get(f"/v1/threads/{thread_id}", headers=api.headers())
        assert (sent.status_code, read.status_code) == (404, 404)
        assert sent.json()["code"] == "not_found"


async def test_a_new_thread_has_no_messages_or_pending_approval(make_api: MakeApi) -> None:
    api = await make_api()
    thread_id = await api.new_thread()

    response = await api.client.get(f"/v1/threads/{thread_id}", headers=api.headers())

    assert response.status_code == 200
    assert response.json()["thread_id"] == thread_id
    assert response.json()["messages"] == []
    assert response.json()["pending_approval"] is None


async def test_reading_a_thread_returns_its_conversation(make_api: MakeApi) -> None:
    api = await make_api(coordinator=[AIMessage("First."), AIMessage("Second.")])
    thread_id = await api.new_thread()
    await api.send(thread_id, "One")
    await api.send(thread_id, "Two")

    response = await api.client.get(f"/v1/threads/{thread_id}", headers=api.headers())

    assert response.json()["messages"] == [
        {"role": "user", "text": "One"},
        {"role": "assistant", "text": "First."},
        {"role": "user", "text": "Two"},
        {"role": "assistant", "text": "Second."},
    ]


async def test_a_message_while_another_runs_is_409_thread_busy(make_api: MakeApi) -> None:
    api = await make_api()
    thread_id = await api.new_thread()
    running = uuid4()
    await ThreadRepository(api.pool).acquire_lease(thread_id, "user:alice", running, LEASE_TTL)

    response = await api.send(thread_id, "Hi")

    assert response.status_code == 409
    assert response.json()["code"] == "thread_busy"
    assert await api.lease_owner(thread_id) == running  # untouched


async def test_messages_past_the_per_minute_limit_are_429(make_api: MakeApi) -> None:
    # A limit of 0 puts the first message over it: two messages can straddle a minute boundary,
    # land in different fixed windows and both pass.
    api = await make_api(limits=LimitsSettings(turns_per_minute=0))
    thread_id = await api.new_thread()

    response = await api.send(thread_id, "Hi")

    assert response.status_code == 429
    assert response.json()["code"] == "rate_limited"
    assert 0 < int(response.headers["retry-after"]) <= 60
    assert await api.lease_owner(thread_id) is None


async def test_a_message_over_the_length_limit_is_422(make_api: MakeApi) -> None:
    api = await make_api(limits=LimitsSettings(max_message_chars=10))
    thread_id = await api.new_thread()

    response = await api.send(thread_id, "x" * 11)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


async def test_a_message_of_only_whitespace_is_422(make_api: MakeApi) -> None:
    api = await make_api()
    thread_id = await api.new_thread()

    response = await api.send(thread_id, " \n\t ")

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"
    assert api.coordinator.sent == []


async def test_a_client_disconnect_stops_the_run_then_clears_the_lease(
    make_api: MakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "HEARTBEAT_S", 0.01)
    coordinator = SlowChatModel(replies=[AIMessage("Too late.")], delay_s=30)
    api = await make_api(coordinator_model=coordinator)
    thread_id = await api.new_thread()
    disconnected = asyncio.Event()

    await asyncio.wait_for(_post_then_disconnect(api, thread_id, disconnected), timeout=10)

    assert disconnected.is_set()
    assert coordinator.stopped  # the model call was cancelled before it replied
    assert coordinator.replies
    assert await api.lease_owner(thread_id) is None


async def _lease_lost(*_: object) -> bool:
    return False


async def _renewal_fails(*_: object) -> bool:
    raise ConnectionError


@pytest.mark.parametrize("renew", [_lease_lost, _renewal_fails], ids=["lost", "renewal-fails"])
async def test_a_lost_lease_ends_the_stream_with_an_error(
    make_api: MakeApi, monkeypatch: pytest.MonkeyPatch, renew: object
) -> None:
    monkeypatch.setattr(runner_module, "HEARTBEAT_S", 0.01)
    monkeypatch.setattr(ThreadService, "renew_lease", renew)
    coordinator = SlowChatModel(replies=[AIMessage("Too late.")], delay_s=30)
    api = await make_api(coordinator_model=coordinator)
    thread_id = await api.new_thread()

    response = await api.send(thread_id, "Hi")

    stream = events(response)
    assert [e["type"] for e in stream] == ["turn.started", "error"]
    assert (stream[-1]["seq"], stream[-1]["code"], stream[-1]["retryable"]) == (2, "internal", True)
    assert coordinator.stopped
    assert await api.lease_owner(thread_id) is None


async def test_an_expired_run_does_not_clear_a_new_runs_lease(
    make_api: MakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "HEARTBEAT_S", 0.02)
    coordinator = SlowChatModel(replies=[AIMessage("Too late.")], delay_s=30)
    api = await make_api(coordinator_model=coordinator)
    thread_id = await api.new_thread()
    run_b = uuid4()

    async def take_over_expired_lease() -> None:
        await coordinator.started.wait()
        # Taken over in one statement: expiring the lease and then calling acquire_lease
        # races the 20 ms heartbeat, which can renew it in between. The repository tests
        # cover acquiring an expired lease.
        async with api.pool.connection() as conn:
            await conn.execute(
                "UPDATE app.threads SET run_lease_owner = %s, run_lease_until = now() + %s "
                "WHERE id = %s",
                (run_b, LEASE_TTL, thread_id),
            )

    response, _ = await asyncio.gather(api.send(thread_id, "Hi"), take_over_expired_lease())

    stream = events(response)
    assert (stream[0]["type"], stream[-1]["type"]) == ("turn.started", "error")
    assert coordinator.stopped
    assert await api.lease_owner(thread_id) == run_b


async def test_a_disconnect_before_body_starts_still_releases_the_lease(make_api: MakeApi) -> None:
    coordinator = SlowChatModel(replies=[AIMessage("Too late.")], delay_s=30)
    api = await make_api(coordinator_model=coordinator)
    thread_id = await api.new_thread()
    disconnected = asyncio.Event()

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            disconnected.set()
            await asyncio.Event().wait()  # disconnect arrives before Starlette enters body()

    await asyncio.wait_for(_post_then_disconnect(api, thread_id, disconnected, send), timeout=10)

    assert await api.lease_owner(thread_id) is None


async def _post_then_disconnect(
    api: Api,
    thread_id: str,
    disconnected: asyncio.Event,
    custom_send: Any = None,
) -> None:
    """Drive the ASGI app directly: send a message, then hang up mid-turn, at a heartbeat."""
    request = {
        "type": "http.request",
        "body": json.dumps({"text": "Hi"}).encode(),
        "more_body": False,
    }
    received = [request]

    async def receive() -> dict[str, Any]:
        if received:
            return received.pop()
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def default_send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and b"heartbeat" in message["body"]:
            disconnected.set()

    headers = [(k.lower().encode(), v.encode()) for k, v in api.headers().items()]
    path = f"/v1/threads/{thread_id}/messages"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [*headers, (b"content-type", b"application/json")],
        "client": ("test", 1),
        "server": ("test", 80),
        "state": {},
    }
    await api.app(scope, receive, custom_send or default_send)
