"""Postgres and Qdrant in testcontainers, bootstrapped and migrated exactly as in compose.

The containers start only for tests that use them, which are marked `integration`.
"""

from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import AsyncQdrantClient
from testcontainers.community.postgres import PostgresContainer
from testcontainers.community.qdrant import QdrantContainer

from shopassist.config import DBSettings, IngestSettings, LLMSettings, QdrantSettings, Settings
from shopassist.infra.db import Pool, create_pool
from shopassist.infra.qdrant import create_client
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.ingestion.pipeline import IngestDeps, ingest
from shopassist.retrieval.embedder import FakeEmbedder
from shopassist.retrieval.sparse import FakeSparseEncoder

ROOT = Path(__file__).resolve().parents[1]
POSTGRES_IMAGE = "postgres:16-alpine"  # same images as compose.yaml
QDRANT_IMAGE = "qdrant/qdrant:v1.20.0"
TEST_REVIEW_CAP = 8  # below the 12 reviews fixture product B0FIX00001 has
FIXTURES = ROOT / "tests" / "fixtures"


CONTAINER_FIXTURES = {"postgres_dsns", "qdrant_url"}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if CONTAINER_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.integration)


@dataclass(frozen=True, slots=True)
class DSNs:
    superuser: str
    migrator: str
    app: str


@pytest.fixture(scope="session")
def postgres_dsns() -> Iterator[DSNs]:
    with PostgresContainer(
        POSTGRES_IMAGE,
        username="postgres",
        password="postgres",  # noqa: S106 - throwaway test container
        dbname="shopassist",
        driver=None,
    ) as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(5432)
        dsns = DSNs(
            superuser=container.get_connection_url(),
            migrator=f"postgresql://migrator:migrator@{host}:{port}/shopassist",
            app=f"postgresql://app:app@{host}:{port}/shopassist",
        )
        with psycopg.connect(dsns.superuser, autocommit=True) as conn:
            conn.execute((ROOT / "migrations" / "bootstrap.sql").read_text(encoding="utf-8"))
        command.upgrade(alembic_config(dsns.migrator), "head")
        yield dsns


def alembic_config(dsn: str) -> Config:
    config = Config(ROOT / "alembic.ini")
    config.attributes["dsn"] = dsn
    return config


@pytest.fixture(scope="session")
def qdrant_url() -> Iterator[str]:
    with QdrantContainer(QDRANT_IMAGE) as container:
        yield f"http://{container.get_container_host_ip()}:{container.get_exposed_port(6333)}"


@pytest.fixture
def settings(postgres_dsns: DSNs, qdrant_url: str) -> Settings:
    return Settings(
        _env_file=None,
        llm=LLMSettings(fake=True),
        db=DBSettings(dsn=postgres_dsns.app, migrator_dsn=postgres_dsns.migrator),
        qdrant=QdrantSettings(url=qdrant_url),
        ingest=IngestSettings(max_reviews_per_product=TEST_REVIEW_CAP),
    )


@pytest.fixture
async def pool(settings: Settings, postgres_dsns: DSNs) -> AsyncIterator[Pool]:
    async with create_pool(settings.db) as pool:
        yield pool
    # The table owner truncates; the app role may only delete.
    with psycopg.connect(postgres_dsns.migrator, autocommit=True) as conn:
        conn.execute(
            "TRUNCATE catalog.products, inventory.warehouses, inventory.stock, "
            "inventory.reservations, commerce.carts, commerce.cart_items, app.users, "
            "app.threads, app.rate_limits CASCADE"
        )


@pytest.fixture
async def qdrant(settings: Settings) -> AsyncIterator[AsyncQdrantClient]:
    async with create_client(settings.qdrant) as client:
        yield client
        # Deleting a collection also deletes the aliases that point to it.
        for collection in (await client.get_collections()).collections:
            await client.delete_collection(collection.name)


@pytest.fixture
async def indexed_fixtures(pool: Pool, qdrant: AsyncQdrantClient, settings: Settings) -> None:
    """The fixture catalog in Postgres and in `products_v1`/`reviews_v1`, with offline vectors."""
    deps = IngestDeps(CatalogRepository(pool), qdrant, FakeEmbedder(), FakeSparseEncoder())
    await ingest(
        deps,
        1,
        FIXTURES / "products.jsonl",
        FIXTURES / "reviews.jsonl",
        qdrant_settings=settings.qdrant,
        review_cap=settings.ingest.max_reviews_per_product,
    )
