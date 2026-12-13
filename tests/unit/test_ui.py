import httpx
import pytest
from streamlit.testing.v1 import AppTest

from shopassist.agents.events import TurnStarted
from ui.app import (
    APIError,
    SignedOutError,
    _problem_detail,
    escape_dollars,
    open_thread,
    stream_events,
    thread_state,
)


def test_escape_dollars_escapes_prices_without_touching_code_or_existing_escapes() -> None:
    raw = r"Buds cost $49.99 and $129.00 (`$HOME` and ```$x + $y``` and \$10)."

    assert escape_dollars(raw) == (
        r"Buds cost \$49.99 and \$129.00 (`$HOME` and ```$x + $y``` and \$10)."
    )


def test_stream_events_parses_sse_and_raises_on_http_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ui.app._auth", lambda: {"Authorization": "Bearer test"})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok":
            payload = (
                "event: turn.started\n"
                'data: {"type":"turn.started","seq":1,"turn_id":"t1","trace_id":"r1"}\n\n'
            )
            return httpx.Response(200, text=payload)
        if request.url.path == "/401":
            return httpx.Response(401, json={"detail": "expired"})
        return httpx.Response(409, json={"detail": "this approval was already answered"})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    monkeypatch.setattr("ui.app.api", lambda: client)

    parsed = list(stream_events("/ok", {}))
    assert parsed == [TurnStarted(seq=1, turn_id="t1", trace_id="r1")]

    with pytest.raises(SignedOutError):
        list(stream_events("/401", {}))

    with pytest.raises(APIError, match="already answered"):
        list(stream_events("/409", {}))


def test_problem_detail_falls_back_when_body_is_not_problem_json() -> None:
    response = httpx.Response(502, text="Bad Gateway")

    assert _problem_detail(response) == "The assistant's server answered 502."


def test_thread_state_restores_the_chat_history_and_pending_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ui.app._auth", lambda: {"Authorization": "Bearer test"})
    pending = {
        "interrupt_id": "i1",
        "turn_id": "t2",
        "actions": [
            {"action_id": "a1", "tool": "add_to_cart", "args": {}, "description": "Add to cart"}
        ],
    }
    thread_id = "00000000-0000-0000-0000-000000000001"
    body = {
        "thread_id": thread_id,
        "messages": [
            {"role": "user", "text": "Any earbuds?"},
            {"role": "assistant", "text": "The Voltix Buds Pro cost $49.99."},
            {"role": "user", "text": "Add them"},
        ],
        "pending_approval": pending,
        "last_active_at": "2026-12-06T10:00:00Z",
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    client = httpx.Client(transport=transport, base_url="http://test")
    monkeypatch.setattr("ui.app.api", lambda: client)

    history, restored = thread_state(thread_id)

    assert history == body["messages"]
    assert restored is not None
    assert (restored.interrupt_id, restored.turn_id) == ("i1", "t2")


def test_restore_does_not_replace_a_thread_on_server_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ui.app._auth", lambda: {})

    def unavailable(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        return httpx.Response(503, json={"detail": "Try later"})

    with httpx.Client(transport=httpx.MockTransport(unavailable), base_url="http://test") as client:
        monkeypatch.setattr("ui.app.api", lambda: client)
        with pytest.raises(APIError, match="Try later"):
            open_thread("existing")


def test_restore_starts_a_new_thread_on_malformed_thread_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("ui.app._auth", lambda: {})
    session: dict[str, object] = {}
    params: dict[str, str] = {}

    class _State(dict[str, object]):
        def __setattr__(self, key: str, value: object) -> None:
            self[key] = value

    state = _State(session)
    monkeypatch.setattr("ui.app.st.session_state", state)
    monkeypatch.setattr("ui.app.st.query_params", params)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(422, json={"detail": "invalid thread id"})
        return httpx.Response(201, json={"thread_id": "new-thread"})

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        monkeypatch.setattr("ui.app.api", lambda: client)
        open_thread("not-a-uuid")

    assert state["thread_id"] == "new-thread"
    assert params["thread"] == "new-thread"


def test_show_cart_renders_active_reservations_below_cart() -> None:
    def _render() -> None:
        from datetime import UTC, datetime
        from decimal import Decimal

        from shopassist.agents.events import CartView, ReservationView
        from ui.app import show_cart

        hold = ReservationView(
            asin="B0EAR00001",
            title="Voltix Buds Pro",
            quantity=2,
            warehouse_id="wh-east",
            expires_at=datetime(2026, 12, 13, 14, 15, tzinfo=UTC),
        )
        show_cart(CartView(items=[], total=Decimal(0), reservations=[hold]))

    at = AppTest.from_function(_render).run()

    assert [s.value for s in at.subheader] == ["Reserved"]
    assert "2 × Voltix Buds Pro  \nwh-east · until 14:15 UTC" in [m.value for m in at.markdown]
