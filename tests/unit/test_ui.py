import httpx
import pytest

from shopassist.agents.events import TurnStarted
from ui.app import APIError, SignedOutError, _problem_detail, escape_dollars, stream_events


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
