"""Let new writers omit the hash while the previous API still selects it during rollout."""

from alembic import op

revision = "0003_retire_product_hash"
down_revision = "0002_cart_additions"


def upgrade() -> None:
    op.execute("ALTER TABLE catalog.products ALTER COLUMN content_hash SET DEFAULT ''")


def downgrade() -> None:
    op.execute("ALTER TABLE catalog.products ALTER COLUMN content_hash DROP DEFAULT")
