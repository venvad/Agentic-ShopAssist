"""`commerce.carts` and `commerce.cart_items`: one active cart per user."""

from collections.abc import Mapping, Sequence
from decimal import Decimal

import psycopg.errors

from shopassist.domain.errors import Conflict
from shopassist.domain.models import Cart, CartItem, LineItem
from shopassist.infra.db import Pool

_SELECT_ITEMS = """
SELECT i.asin, p.title, i.quantity, i.unit_price
FROM commerce.carts c
JOIN commerce.cart_items i ON i.cart_id = c.id
JOIN catalog.products p ON p.asin = i.asin
WHERE c.user_id = %s AND c.status = 'active'
ORDER BY i.added_at, i.asin
"""

_CREATE_CART = """
INSERT INTO commerce.carts (user_id) VALUES (%s)
ON CONFLICT (user_id) WHERE status = 'active' DO NOTHING
"""

# No row is inserted when the cart already holds this addition.
_RECORD_ADDITION = """
INSERT INTO commerce.cart_additions (cart_id, idempotency_key)
SELECT id, %s FROM commerce.carts WHERE user_id = %s AND status = 'active'
ON CONFLICT DO NOTHING
"""

_ADD_ITEM = """
INSERT INTO commerce.cart_items (cart_id, asin, quantity, unit_price)
SELECT id, %s, %s, %s FROM commerce.carts WHERE user_id = %s AND status = 'active'
ON CONFLICT (cart_id, asin) DO UPDATE SET
  quantity = commerce.cart_items.quantity + EXCLUDED.quantity, unit_price = EXCLUDED.unit_price
"""

# Reduces the line only while units remain; removing as many as it holds, or more, deletes it.
_REDUCE_ITEM = """
UPDATE commerce.cart_items SET quantity = quantity - %(quantity)s
WHERE asin = %(asin)s AND quantity > %(quantity)s AND cart_id = (
  SELECT id FROM commerce.carts WHERE user_id = %(user_id)s AND status = 'active')
"""

_REMOVE_ITEM = """
DELETE FROM commerce.cart_items
WHERE asin = %(asin)s AND cart_id = (
  SELECT id FROM commerce.carts WHERE user_id = %(user_id)s AND status = 'active')
"""


class CartRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def get(self, user_id: str) -> Cart:
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(_SELECT_ITEMS, (user_id,))).fetchall()
        return Cart(
            tuple(
                CartItem(row["asin"], row["title"], row["quantity"], row["unit_price"])
                for row in rows
            )
        )

    async def add(
        self,
        user_id: str,
        items: Sequence[LineItem],
        unit_prices: Mapping[str, Decimal],
        *,
        idempotency_key: str | None = None,
    ) -> None:
        # Sorted by ASIN to match InventoryRepository._LOCK_CART_ITEMS and avoid AB-BA deadlocks.
        ordered = sorted(items, key=lambda item: item.asin)
        try:
            async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.execute(_CREATE_CART, (user_id,))
                if idempotency_key is not None:
                    await cur.execute(_RECORD_ADDITION, (idempotency_key, user_id))
                    if cur.rowcount == 0:
                        return
                await cur.executemany(
                    _ADD_ITEM,
                    [
                        (item.asin, item.quantity, unit_prices[item.asin], user_id)
                        for item in ordered
                    ],
                )
        except psycopg.errors.CheckViolation as exc:
            msg = "cart item quantity must be between 1 and 20"
            raise Conflict(msg) from exc

    async def remove(self, user_id: str, asin: str, quantity: int | None) -> bool:
        params = {"user_id": user_id, "asin": asin, "quantity": quantity}
        async with self._pool.connection() as conn, conn.transaction():
            if quantity is not None and (await conn.execute(_REDUCE_ITEM, params)).rowcount:
                return True
            cursor = await conn.execute(_REMOVE_ITEM, params)
        return cursor.rowcount > 0
