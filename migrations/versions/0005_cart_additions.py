"""Record each approved addition in the same transaction as its cart lines."""

from alembic import op

revision = "0005_cart_additions"
down_revision = "0004_drop_additions_and_hash"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE commerce.cart_additions (
            cart_id uuid REFERENCES commerce.carts(id) ON DELETE CASCADE,
            idempotency_key text NOT NULL,
            quantities jsonb NOT NULL,
            PRIMARY KEY (cart_id, idempotency_key))
    """)


def downgrade() -> None:
    op.execute("DROP TABLE commerce.cart_additions")
