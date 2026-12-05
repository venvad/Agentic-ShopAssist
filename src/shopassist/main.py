"""Composition root: builds the app and wires infrastructure into it at startup."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

import structlog
from fastapi import FastAPI

from shopassist.api.middleware import RequestContextMiddleware
from shopassist.api.routes import health
from shopassist.config import ApiKeyName, Settings
from shopassist.infra import db, qdrant
from shopassist.observability.logging import configure_logging

log = structlog.get_logger()

# The chat path uses all three providers (embeddings, chat models with fallback, reranking).
PROVIDER_KEYS: tuple[ApiKeyName, ...] = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app.

    Run with `uvicorn shopassist.main:create_app --factory` so settings are read when the
    server starts, not when the module is imported.
    """
    settings = settings or Settings()
    settings.require_api_keys(*PROVIDER_KEYS)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log.level, settings.app_version)
        async with (
            db.create_pool(settings.db) as pool,
            qdrant.create_client(settings.qdrant) as qdrant_client,
        ):
            app.state.settings = settings
            app.state.readiness_checks = {
                "postgres": partial(db.ping, pool),
                "qdrant": partial(qdrant.ping, qdrant_client),
            }
            log.info("app.started", env=settings.env)
            yield
        log.info("app.stopped")

    app = FastAPI(title="shopassist", version=settings.app_version, lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health.router)
    return app
