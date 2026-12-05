"""Alembic environment: runs the SQL-only migrations as the `migrator` role."""

from alembic import context
from sqlalchemy import create_engine, pool

from shopassist.config import Settings


def _url() -> str:
    url = context.config.get_main_option("sqlalchemy.url") or Settings().db.migrator_dsn
    # The DSN is shared with psycopg; SQLAlchemy needs the driver named explicitly.
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def run_migrations_online() -> None:
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        # migrator owns schema `app` but has no CREATE on `public`.
        context.configure(connection=connection, version_table_schema="app")
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run_migrations_online()
