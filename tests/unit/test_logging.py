import json

import pytest
import structlog

from shopassist.observability.logging import configure_logging


def test_configure_logging_emits_json_with_version_and_context(
    capsys: pytest.CaptureFixture[str],
) -> None:
    try:
        configure_logging("INFO", "sha-test")
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id="req-123")
        log = structlog.get_logger()
        log.debug("ignored.debug")
        log.info("health.checked", ok=True)
    finally:
        structlog.contextvars.clear_contextvars()
        structlog.reset_defaults()

    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "health.checked"
    assert payload["level"] == "info"
    assert payload["version"] == "sha-test"
    assert payload["request_id"] == "req-123"
    assert payload["ok"] is True
    assert "timestamp" in payload
