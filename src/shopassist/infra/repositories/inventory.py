"""`inventory.warehouses` and `inventory.stock`."""

from collections.abc import Sequence

from shopassist.domain.models import StockLevel, Warehouse
from shopassist.infra.db import Pool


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
