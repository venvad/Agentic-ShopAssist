"""`inventory.warehouses`, `inventory.stock` and `inventory.reservations`."""

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from shopassist.domain.errors import Conflict, NotInCart
from shopassist.domain.inventory import RESERVATION_TTL, allocate
from shopassist.domain.models import LineItem, Reservation, StockLevel, Warehouse, quantities
from shopassist.infra.db import Pool

# A fixed row order prevents deadlocks between orders with overlapping products.
_LOCK_STOCK = """
SELECT warehouse_id, asin FROM inventory.stock
WHERE asin = ANY(%s) ORDER BY asin, warehouse_id FOR UPDATE
"""

# Expired reservations stop counting as soon as they expire; no cleanup job is needed.
_AVAILABLE = """
SELECT s.warehouse_id, s.asin, s.on_hand - COALESCE(SUM(r.quantity), 0) AS available
FROM inventory.stock s
LEFT JOIN inventory.reservations r
  ON r.warehouse_id = s.warehouse_id AND r.asin = s.asin
  AND r.status = 'active' AND r.expires_at > now()
WHERE s.asin = ANY(%s)
GROUP BY s.warehouse_id, s.asin, s.on_hand
"""

_LOCK_CART_ITEMS = """
SELECT i.cart_id, i.asin, i.quantity
FROM commerce.carts c
JOIN commerce.cart_items i ON i.cart_id = c.id
WHERE c.user_id = %s AND c.status = 'active' AND i.asin = ANY(%s)
ORDER BY i.asin
FOR UPDATE OF i
"""

_DECREMENT_CART_ITEM = """
UPDATE commerce.cart_items SET quantity = quantity - %s
WHERE cart_id = %s AND asin = %s
"""

_DELETE_CART_ITEM = """
DELETE FROM commerce.cart_items
WHERE cart_id = %s AND asin = %s
"""

_RESERVATIONS_FOR_KEY = """
SELECT id, user_id, warehouse_id, asin, quantity, expires_at FROM inventory.reservations
WHERE idempotency_key = %s ORDER BY warehouse_id, asin
"""

_ACTIVE_RESERVATIONS_FOR_USER = """
SELECT id, user_id, warehouse_id, asin, quantity, expires_at FROM inventory.reservations
WHERE user_id = %s AND status = 'active' AND expires_at > now()
ORDER BY expires_at, asin, warehouse_id
"""

_INSERT_RESERVATION = """
INSERT INTO inventory.reservations
  (user_id, warehouse_id, asin, quantity, idempotency_key, expires_at)
VALUES (%s, %s, %s, %s, %s, now() + %s)
ON CONFLICT (idempotency_key, warehouse_id, asin) DO NOTHING
"""


class InventoryRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def seed(self, warehouses: Sequence[Warehouse], stock: Sequence[StockLevel]) -> int:
        """Insert warehouses and stock rows that don't exist yet; returns stock rows inserted.

        Existing rows are never changed, so re-seeding keeps on-hand counts that moved since.
        """
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO inventory.warehouses (id, name, location) VALUES (%s, %s, %s) "
                "ON CONFLICT DO NOTHING",
                [(w.id, w.name, w.location) for w in warehouses],
            )
            await cur.executemany(
                "INSERT INTO inventory.stock (warehouse_id, asin, on_hand) VALUES (%s, %s, %s) "
                "ON CONFLICT DO NOTHING",
                [(s.warehouse_id, s.asin, s.on_hand) for s in stock],
            )
            return cur.rowcount

    async def get_availability(self, asins: Sequence[str]) -> dict[str, dict[str, int]]:
        if not asins:
            return {}
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(_AVAILABLE, (list(asins),))).fetchall()
        return _by_asin(rows)

    async def list_reservations(self, user_id: str) -> list[Reservation]:
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(_ACTIVE_RESERVATIONS_FOR_USER, (user_id,))).fetchall()
        return [_to_reservation(row) for row in rows]

    async def reserve(
        self,
        user_id: str,
        idempotency_key: str,
        items: Sequence[LineItem],
        *,
        ttl: timedelta = RESERVATION_TTL,
    ) -> list[Reservation]:
        """Move every line from the active cart into reservations in one transaction, or fail."""
        requested = quantities(items)
        asins = sorted(requested)
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(_LOCK_STOCK, (asins,))
            # Checked after the locks: an identical retry waits above, then finds these rows
            # without decrementing the cart a second time.
            await cur.execute(_RESERVATIONS_FOR_KEY, (idempotency_key,))
            existing = await cur.fetchall()
            if existing:
                held = [_to_reservation(row) for row in existing]
                same_owner = all(row["user_id"] == user_id for row in existing)
                if not same_owner or quantities(held) != requested:
                    msg = "this reservation key belongs to another user or order"
                    raise Conflict(msg)
                return held
            await cur.execute(_LOCK_CART_ITEMS, (user_id, asins))
            in_cart = {
                row["asin"]: (row["cart_id"], row["quantity"]) for row in await cur.fetchall()
            }
            for asin, quantity in requested.items():
                held_in_cart = in_cart[asin][1] if asin in in_cart else 0
                if held_in_cart < quantity:
                    raise NotInCart(asin, quantity, held_in_cart)
            await cur.execute(_AVAILABLE, (asins,))
            allocations = allocate(items, _by_asin(await cur.fetchall()))
            await cur.executemany(
                _INSERT_RESERVATION,
                [
                    (user_id, a.warehouse_id, a.asin, a.quantity, idempotency_key, ttl)
                    for a in allocations
                ],
            )
            for asin, quantity in requested.items():
                cart_id, held_in_cart = in_cart[asin]
                if held_in_cart > quantity:
                    await cur.execute(_DECREMENT_CART_ITEM, (quantity, cart_id, asin))
                else:
                    await cur.execute(_DELETE_CART_ITEM, (cart_id, asin))
            await cur.execute(_RESERVATIONS_FOR_KEY, (idempotency_key,))
            return [_to_reservation(row) for row in await cur.fetchall()]


# psycopg's dict_row factory types row values as dict[str, Any].
def _by_asin(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    available: dict[str, dict[str, int]] = {}
    for row in rows:
        available.setdefault(row["asin"], {})[row["warehouse_id"]] = row["available"]
    return available


def _to_reservation(row: dict[str, Any]) -> Reservation:
    return Reservation(
        id=row["id"],
        warehouse_id=row["warehouse_id"],
        asin=row["asin"],
        quantity=row["quantity"],
        expires_at=row["expires_at"],
    )
