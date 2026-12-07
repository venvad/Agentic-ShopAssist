"""Structured JSON logging to stdout."""

import hashlib
import logging

import structlog

USER_HASH_CHARS = 12


def configure_logging(level: str, version: str) -> None:
    """Configure structlog to emit one JSON object per line on stdout.

    Context bound with `structlog.contextvars.bind_contextvars` (for example `request_id`)
    is merged into every event. `version` is attached to every event.
    """
    log_level = logging.getLevelNamesMapping()[level.upper()]
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _add_version(version),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def _add_version(version: str) -> structlog.types.Processor:
    def processor(
        _logger: structlog.types.WrappedLogger,
        _method: str,
        event: structlog.types.EventDict,
    ) -> structlog.types.EventDict:
        event["version"] = version
        return event

    return processor


def user_hash(user_id: str) -> str:
    """A short, stable stand-in for a user in logs and traces, which never carry the username."""
    return hashlib.sha256(user_id.encode()).hexdigest()[:USER_HASH_CHARS]
