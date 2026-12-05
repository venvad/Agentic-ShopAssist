"""Initial schema: catalog, users, threads, rate limits, carts and inventory (spec §6.2).

Schemas and roles come from migrations/bootstrap.sql; migrator has no CREATE on the database.
"""

from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None

UPGRADE = (
    """
    CREATE TABLE catalog.products (
      asin text PRIMARY KEY,
      title text NOT NULL,
      features text[] NOT NULL DEFAULT '{}',
      description text,
      category text,
      price numeric(10,2) CHECK (price > 0),
      currency char(3) NOT NULL DEFAULT 'USD',
      image_url text,
      avg_rating numeric(3,2),
      rating_count integer,
      content_hash text NOT NULL,
      updated_at timestamptz NOT NULL DEFAULT now())
    """,
    """
    CREATE TABLE app.users (
      username text PRIMARY KEY CHECK (username ~ '^[a-z0-9_-]{3,32}$'),
      password_hash text NOT NULL,
      created_at timestamptz NOT NULL DEFAULT now())
    """,
    """
    CREATE TABLE app.threads (
      id uuid PRIMARY KEY,
      user_id text NOT NULL,
      created_at timestamptz NOT NULL DEFAULT now(),
      last_active_at timestamptz NOT NULL DEFAULT now(),
      run_lease_until timestamptz,
      run_lease_owner uuid)
    """,
    "CREATE INDEX threads_user ON app.threads (user_id, last_active_at DESC)",
    """
    CREATE TABLE app.rate_limits (
      bucket_key text PRIMARY KEY,
      window_start timestamptz NOT NULL,
      count integer NOT NULL)
    """,
    """
    CREATE TABLE commerce.carts (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      user_id text NOT NULL,
      status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'checked_out')),
      created_at timestamptz NOT NULL DEFAULT now())
    """,
    "CREATE UNIQUE INDEX one_active_cart ON commerce.carts (user_id) WHERE status = 'active'",
    """
    CREATE TABLE commerce.cart_items (
      cart_id uuid REFERENCES commerce.carts(id) ON DELETE CASCADE,
      asin text REFERENCES catalog.products(asin),
      quantity integer NOT NULL CHECK (quantity BETWEEN 1 AND 20),
      unit_price numeric(10,2) NOT NULL,
      added_at timestamptz NOT NULL DEFAULT now(),
      PRIMARY KEY (cart_id, asin))
    """,
    "CREATE TABLE inventory.warehouses (id text PRIMARY KEY, name text NOT NULL, location text)",
    """
    CREATE TABLE inventory.stock (
      warehouse_id text REFERENCES inventory.warehouses(id),
      asin text REFERENCES catalog.products(asin),
      on_hand integer NOT NULL CHECK (on_hand >= 0),
      PRIMARY KEY (warehouse_id, asin))
    """,
    """
    CREATE TABLE inventory.reservations (
      id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
      user_id text NOT NULL,
      warehouse_id text NOT NULL,
      asin text NOT NULL,
      quantity integer NOT NULL CHECK (quantity > 0),
      status text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'released', 'fulfilled')),
      idempotency_key text NOT NULL,
      expires_at timestamptz NOT NULL,
      created_at timestamptz NOT NULL DEFAULT now(),
      FOREIGN KEY (warehouse_id, asin) REFERENCES inventory.stock (warehouse_id, asin),
      UNIQUE (idempotency_key, warehouse_id, asin))
    """,
    """
    CREATE INDEX active_res ON inventory.reservations (warehouse_id, asin)
    WHERE status = 'active'
    """,
)

DOWNGRADE = (
    "DROP TABLE inventory.reservations",
    "DROP TABLE inventory.stock",
    "DROP TABLE inventory.warehouses",
    "DROP TABLE commerce.cart_items",
    "DROP TABLE commerce.carts",
    "DROP TABLE app.rate_limits",
    "DROP TABLE app.threads",
    "DROP TABLE app.users",
    "DROP TABLE catalog.products",
)


def upgrade() -> None:
    for statement in UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWNGRADE:
        op.execute(statement)
