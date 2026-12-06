"""Warehouse stock and reservations (spec §6.3)."""

from collections.abc import Sequence
from datetime import timedelta

from shopassist.domain.errors import InsufficientStock
from shopassist.domain.models import Allocation, LineItem, Reservation
from shopassist.domain.ports import InventoryStore, StockAvailability

RESERVATION_TTL = timedelta(minutes=30)


class InventoryService:
    def __init__(self, inventory: InventoryStore) -> None:
        self._inventory = inventory

    async def check_availability(self, asins: Sequence[str]) -> dict[str, dict[str, int]]:
        """Units available per warehouse for each stocked ASIN; unstocked ASINs are omitted."""
        return await self._inventory.availability(asins)

    async def reserve(
        self, user_id: str, idempotency_key: str, items: Sequence[LineItem]
    ) -> list[Reservation]:
        """Hold stock for 30 minutes, all lines or none.

        Retrying with the same `idempotency_key` returns the original reservations.

        Raises:
            InsufficientStock: a line can't be filled from all warehouses together.
            Conflict: the key was already used by another user.
        """
        return await self._inventory.reserve(
            user_id, idempotency_key, items, allocate, RESERVATION_TTL
        )


def allocate(items: Sequence[LineItem], available: StockAvailability) -> list[Allocation]:
    """Fill each line from the warehouse with the most units available, then the next.

    Ties go to the lower `warehouse_id`, so the same stock always gives the same result.
    Raises `InsufficientStock` if any line can't be filled.
    """
    remaining = {asin: dict(stock) for asin, stock in available.items()}
    allocations = []
    for item in items:
        stock = remaining.get(item.asin, {})
        total = sum(stock.values())
        if total < item.quantity:
            raise InsufficientStock(item.asin, item.quantity, total)
        needed = item.quantity
        for warehouse_id in sorted(stock, key=lambda w: (-stock[w], w)):
            if needed == 0:
                break
            take = min(needed, stock[warehouse_id])
            allocations.append(Allocation(warehouse_id, item.asin, take))
            stock[warehouse_id] -= take
            needed -= take
    return allocations
