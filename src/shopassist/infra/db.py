"""The single PostgreSQL connection pool per process."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from shopassist.config import DbSettings

# psycopg's dict_row factory types row values as dict[str, Any].
Pool = AsyncConnectionPool[AsyncConnection[dict[str, Any]]]


@asynccontextmanager
async def create_pool(settings: DbSettings) -> AsyncIterator[Pool]:
    """Open the shared pool for the app's lifetime.

    Connections use autocommit and dict rows, as required by the LangGraph Postgres
    checkpointer that shares this pool. The pool opens without waiting, so the app starts
    even while the database is down (readiness reports it instead).
    """
    pool: Pool = AsyncConnectionPool(
        conninfo=settings.dsn,
        min_size=settings.pool_min,
        max_size=settings.pool_max,
        kwargs={"autocommit": True, "row_factory": dict_row},
        connection_class=AsyncConnection[dict[str, Any]],  # matches dict_row factory above
        open=False,
    )
    await pool.open(wait=False)
    try:
        yield pool
    finally:
        await pool.close()


async def ping(pool: Pool) -> None:
    """Run `SELECT 1`; raises if the database can't be reached."""
    async with pool.connection() as conn:
        await conn.execute("SELECT 1")
