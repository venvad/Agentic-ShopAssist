"""Drop unused cart_additions receipts and retired catalog.products.content_hash."""

from alembic import op

revision = "0004_drop_additions_and_hash"
down_revision = "0003_retire_product_hash"


def upgrade() -> None:
    op.execute("DROP TABLE IF EXISTS commerce.cart_additions")
    op.execute("ALTER TABLE catalog.products DROP COLUMN IF EXISTS content_hash")


def downgrade() -> None:
    op.execute("ALTER TABLE catalog.products ADD COLUMN content_hash text NOT NULL DEFAULT ''")
    op.execute("""
        CREATE TABLE commerce.cart_additions (
            cart_id uuid REFERENCES commerce.carts(id) ON DELETE CASCADE,
            idempotency_key text NOT NULL,
            quantities jsonb NOT NULL,
            PRIMARY KEY (cart_id, idempotency_key))
    """)
