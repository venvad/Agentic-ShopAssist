"""Warehouse stock and reservations."""

from collections.abc import Mapping, Sequence
from datetime import timedelta
from decimal import Decimal

from shopassist.domain.errors import InsufficientStock
from shopassist.domain.models import Allocation, LineItem, Reservation, quantities
from shopassist.domain.ports import InventoryStore, StockAvailability

RESERVATION_TTL = timedelta(minutes=30)


class InventoryService:
    def __init__(self, inventory: InventoryStore) -> None:
        self._inventory = inventory

    async def check_availability(self, asins: Sequence[str]) -> dict[str, dict[str, int]]:
        """Units available per warehouse for each stocked ASIN; unstocked ASINs are omitted."""
        return await self._inventory.get_availability(asins)

    async def reserve(
        self,
        user_id: str,
        idempotency_key: str,
        items: Sequence[LineItem],
        *,
        approved_prices: Mapping[str, Decimal | None] | None = None,
    ) -> list[Reservation]:
        """Hold stock for 30 minutes, all lines or none.

        Retrying with the same `idempotency_key` returns the original reservations.

        Raises:
            InsufficientStock: a line can't be filled from all warehouses together.
            Conflict: the key was already used for another user or order.
        """
        return await self._inventory.reserve(
            user_id,
            idempotency_key,
            items,
            allocate,
            RESERVATION_TTL,
            approved_prices=approved_prices,
        )


def allocate(items: Sequence[LineItem], available: StockAvailability) -> list[Allocation]:
    """Fill each line from the warehouse with the most units available, then the next.

    Repeated ASINs are merged first so each `(warehouse_id, asin)` appears at most once.
    Ties go to the lower `warehouse_id`, so the same stock always gives the same result.
    Raises `InsufficientStock` if any line can't be filled.
    """
    requested = quantities(items)
    allocations = []
    for asin, quantity in requested.items():
        stock = available.get(asin, {})
        total = sum(stock.values())
        if total < quantity:
            raise InsufficientStock(asin, quantity, total)
        needed = quantity
        for warehouse_id in sorted(stock, key=lambda w: (-stock[w], w)):
            if needed == 0:
                break
            take = min(needed, stock[warehouse_id])
            if take > 0:
                allocations.append(Allocation(warehouse_id, asin, take))
                needed -= take
    return allocations
