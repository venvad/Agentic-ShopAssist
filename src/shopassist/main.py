"""Composition root: builds the app and wires infrastructure into it at startup."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

import cohere
import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers import LangChainTracer
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langsmith import Client
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from shopassist.agents.graph import ParentGraph, build_graph, checkpoint_serializer
from shopassist.agents.runner import AgentRunner
from shopassist.api.deps import AppDeps
from shopassist.api.errors import install_error_handlers
from shopassist.api.middleware import REQUEST_ID_HEADER, RequestContextMiddleware
from shopassist.api.rate_limit import LoginRateLimiter
from shopassist.api.routes import approvals, auth, cart, feedback, health, threads
from shopassist.config import APIKeyName, Settings
from shopassist.domain.ports import Embedder, Reranker, SparseEncoder
from shopassist.infra import db, qdrant
from shopassist.infra.langsmith import create_client as create_langsmith_client
from shopassist.infra.langsmith import record_feedback
from shopassist.infra.repositories.carts import CartRepository
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.infra.repositories.rate_limits import RateLimitRepository
from shopassist.infra.repositories.threads import ThreadRepository
from shopassist.infra.repositories.users import UserRepository
from shopassist.llm.gateway import LLMGateway, create_gateway, offline_gateway
from shopassist.observability.logging import configure_logging
from shopassist.retrieval.embedder import CachedEmbedder, FakeEmbedder, OpenAIEmbedder
from shopassist.retrieval.hybrid import QdrantHybridRetriever
from shopassist.retrieval.rerank import CohereReranker, NoopReranker
from shopassist.retrieval.sparse import BM25Encoder, FakeSparseEncoder
from shopassist.services.cart_service import CartService
from shopassist.services.catalog_service import CatalogService
from shopassist.services.inventory_service import InventoryService
from shopassist.services.thread_service import ThreadService

log = structlog.get_logger()

# The chat path uses all three providers (embeddings, chat models with fallback, reranking).
PROVIDER_KEYS: tuple[APIKeyName, ...] = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY")
OPENAI_RETRIES = 3
MAX_BODY_BYTES = 16 * 1024

type SearchProviders = tuple[Embedder, SparseEncoder, Reranker]


def create_app(settings: Settings | None = None, gateway: LLMGateway | None = None) -> FastAPI:
    """Build the FastAPI app.

    Run with `uvicorn shopassist.main:create_app --factory` so settings are read when the
    server starts, not when the module is imported. Tests pass scripted models as `gateway`.
    """
    settings = settings or Settings()
    settings.require_api_keys(*PROVIDER_KEYS)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log.level, settings.app_version)
        async with (
            db.create_pool(settings.db) as pool,
            qdrant.create_client(settings.qdrant) as qdrant_client,
            search_providers(settings) as providers,
            create_langsmith_client(settings) as langsmith_client,
        ):
            checkpointer = AsyncPostgresSaver(pool, serde=checkpoint_serializer())
            await checkpointer.setup()
            models = gateway or (
                offline_gateway() if settings.llm.fake else create_gateway(settings)
            )
            graph = build_graph(models, settings.agent, checkpointer)
            app.state.deps = build_dependencies(
                settings, pool, qdrant_client, providers, graph, langsmith_client
            )
            app.state.readiness_checks = {
                "postgres": partial(db.ping, pool),
                "qdrant": partial(qdrant.ping, qdrant_client),
            }
            log.info(
                "app.started",
                env=settings.env,
                offline=settings.llm.fake,
                tracing=langsmith_client is not None,
            )
            yield
        log.info("app.stopped")

    app = FastAPI(
        title="shopassist",
        version=settings.app_version,
        lifespan=lifespan,
        max_body_size=MAX_BODY_BYTES,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)
    for module in (health, auth, threads, approvals, cart, feedback):
        app.include_router(module.router)
    return app


def build_dependencies(
    settings: Settings,
    pool: db.Pool,
    qdrant_client: AsyncQdrantClient,
    providers: SearchProviders,
    graph: ParentGraph,
    langsmith_client: Client | None = None,
) -> AppDeps:
    """Wire the repositories, services and agent runner the routes use.

    With a LangSmith client, every turn is traced and shopper feedback is attached to its trace.
    """
    embedder, sparse, reranker = providers
    retriever = QdrantHybridRetriever(
        qdrant_client,
        CachedEmbedder(embedder),
        sparse,
        settings.qdrant.products_alias,
        settings.qdrant.reviews_alias,
        settings.retrieval.candidates,
    )
    catalog_repository = CatalogRepository(pool)
    inventory_repository = InventoryRepository(pool)
    # Passed in each run's config rather than switched on through LangChain's environment
    # variables, so `Settings` stays the only place configuration is read.
    tracers: list[BaseCallbackHandler] = (
        [LangChainTracer(project_name=settings.langsmith_project, client=langsmith_client)]
        if langsmith_client
        else []
    )
    return AppDeps(
        settings=settings,
        users=UserRepository(pool),
        login_limiter=LoginRateLimiter(),
        threads=ThreadService(ThreadRepository(pool), RateLimitRepository(pool), settings.limits),
        catalog=CatalogService(
            retriever,
            catalog_repository,
            reranker,
            rerank_reviews=settings.retrieval.rerank_reviews,
        ),
        carts=CartService(CartRepository(pool), catalog_repository, inventory_repository),
        inventory=InventoryService(inventory_repository),
        runner=AgentRunner(
            graph,
            settings.agent.turn_timeout_s,
            callbacks=tracers,
            app_version=settings.app_version,
        ),
        record_feedback=(
            partial(record_feedback, langsmith_client, settings.langsmith_project)
            if langsmith_client
            else None
        ),
    )


@asynccontextmanager
async def search_providers(settings: Settings) -> AsyncIterator[SearchProviders]:
    """The query embedder, BM25 encoder and reranker: real providers, or offline fakes."""
    if settings.llm.fake:
        yield FakeEmbedder(), FakeSparseEncoder(), NoopReranker()
        return
    settings.require_api_keys("OPENAI_API_KEY", "COHERE_API_KEY")
    openai_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
    cohere_key = settings.cohere_api_key.get_secret_value() if settings.cohere_api_key else None
    async with (
        AsyncOpenAI(api_key=openai_key, max_retries=OPENAI_RETRIES) as openai_client,
        cohere.AsyncClientV2(api_key=cohere_key) as cohere_client,
    ):
        timeout_s = settings.retrieval.rerank_timeout_ms / 1000
        yield (
            OpenAIEmbedder(openai_client),
            await BM25Encoder.load(),
            CohereReranker(cohere_client, timeout_s),
        )
