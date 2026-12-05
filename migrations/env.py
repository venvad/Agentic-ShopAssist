"""Alembic environment: runs the SQL-only migrations as the `migrator` role."""

import psycopg
from alembic import context
from sqlalchemy import create_engine, pool

from shopassist.config import Settings


def run_migrations_online() -> None:
    # Callers such as the tests pass a DSN in `attributes`; otherwise DB__MIGRATOR_DSN.
    dsn: str = context.config.attributes.get("dsn") or Settings().db.migrator_dsn
    # psycopg opens the connection itself, so any DSN the app accepts works here too
    # (postgresql://, postgres:// or key=value), with no URL rewriting for SQLAlchemy.
    engine = create_engine(
        "postgresql+psycopg://", creator=lambda: psycopg.connect(dsn), poolclass=pool.NullPool
    )
    with engine.connect() as connection:
        # migrator owns schema `app` but has no CREATE on `public`.
        context.configure(connection=connection, version_table_schema="app")
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run_migrations_online()
