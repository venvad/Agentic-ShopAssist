import psycopg
import pytest
from alembic import command

from tests.conftest import DSNs, alembic_config

TABLES = {
    "app.users", "app.threads", "app.rate_limits", "catalog.products", "commerce.carts",
    "commerce.cart_additions", "commerce.cart_items",
    "inventory.warehouses", "inventory.stock", "inventory.reservations",
}  # fmt: skip


def _tables(dsn: str) -> set[str]:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT schemaname || '.' || tablename FROM pg_tables "
            "WHERE schemaname IN ('app', 'catalog', 'commerce', 'inventory')"
        ).fetchall()
    return {row[0] for row in rows}


def test_migrations_create_every_table_and_version_lives_in_app(postgres_dsns: DSNs) -> None:
    assert _tables(postgres_dsns.migrator) == TABLES | {"app.alembic_version"}


def test_downgrade_and_upgrade_round_trip(postgres_dsns: DSNs) -> None:
    config = alembic_config(postgres_dsns.migrator)

    command.downgrade(config, "base")
    assert _tables(postgres_dsns.migrator) == {"app.alembic_version"}

    command.upgrade(config, "head")
    assert _tables(postgres_dsns.migrator) == TABLES | {"app.alembic_version"}


def test_app_role_can_write_rows_but_not_change_tables(postgres_dsns: DSNs) -> None:
    with psycopg.connect(postgres_dsns.app, autocommit=True) as conn:
        conn.execute("INSERT INTO inventory.warehouses (id, name) VALUES ('wh-x', 'X')")
        conn.execute("DELETE FROM inventory.warehouses WHERE id = 'wh-x'")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("ALTER TABLE catalog.products ADD COLUMN extra text")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("CREATE TABLE catalog.extra (id int)")


def test_app_role_creates_unqualified_tables_in_langgraph(postgres_dsns: DSNs) -> None:
    # The LangGraph checkpointer (M4) creates unqualified table names as the app role.
    with psycopg.connect(postgres_dsns.app, autocommit=True) as conn:
        conn.execute("CREATE TABLE probe (id int)")
        schema = conn.execute(
            "SELECT schemaname FROM pg_tables WHERE tablename = 'probe'"
        ).fetchone()
        conn.execute("DROP TABLE probe")

    assert schema == ("langgraph",)


@pytest.mark.parametrize("form", ["postgres_scheme", "key_value"])
def test_migrations_accept_any_dsn_form_psycopg_accepts(postgres_dsns: DSNs, form: str) -> None:
    info = psycopg.conninfo.conninfo_to_dict(postgres_dsns.migrator)
    dsns = {
        "postgres_scheme": postgres_dsns.migrator.replace("postgresql://", "postgres://", 1),
        "key_value": psycopg.conninfo.make_conninfo(**info),
    }

    command.upgrade(alembic_config(dsns[form]), "head")

    assert _tables(postgres_dsns.migrator) == TABLES | {"app.alembic_version"}
