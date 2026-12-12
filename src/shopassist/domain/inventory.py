"""Warehouse stock and reservations."""

from collections.abc import Mapping, Sequence
from datetime import timedelta

from shopassist.domain.errors import InsufficientStock
from shopassist.domain.models import Allocation, LineItem, quantities

type StockAvailability = Mapping[str, Mapping[str, int]]

RESERVATION_TTL = timedelta(minutes=30)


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
