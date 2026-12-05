"""Liveness and readiness probes (no authentication)."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

READY_TIMEOUT_S = 0.5

ReadinessCheck = Callable[[], Awaitable[object]]

router = APIRouter(prefix="/health", tags=["health"])
log = structlog.get_logger()


@router.get("/live")
async def live() -> dict[str, str]:
    """The process is up and serving requests."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> JSONResponse:
    """Every dependency answers within the time limit; otherwise 503."""
    checks: Mapping[str, ReadinessCheck] = request.app.state.readiness_checks
    results = await asyncio.gather(*(_run(name, check) for name, check in checks.items()))
    statuses = dict(results)
    healthy = all(status == "ok" for status in statuses.values())
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ok" if healthy else "unavailable", "checks": statuses},
    )


async def _run(name: str, check: ReadinessCheck) -> tuple[str, str]:
    try:
        async with asyncio.timeout(READY_TIMEOUT_S):
            await check()
    except TimeoutError:
        log.warning("health.check_timeout", check=name)
        return name, "timeout"
    except Exception as exc:  # noqa: BLE001 - any failure means "not ready"; it is logged
        log.warning("health.check_failed", check=name, error=type(exc).__name__)
        return name, "error"
    return name, "ok"
