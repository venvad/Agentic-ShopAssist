"""Deterministic warehouse stock for every catalog product."""

import hashlib
import random
from collections.abc import Iterable

from shopassist.domain.models import StockLevel, Warehouse
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository

WAREHOUSES = (
    Warehouse("wh-east", "East", "Newark"),
    Warehouse("wh-central", "Central", "Chicago"),
    Warehouse("wh-west", "West", "Reno"),
)
MAX_ON_HAND = 25


def on_hand(asin: str, warehouse_id: str) -> int:
    """Units in stock, the same in every process (unlike the randomized built-in `hash()`)."""
    seed = int.from_bytes(hashlib.sha256(f"{asin}|{warehouse_id}".encode()).digest()[:8], "big")
    return random.Random(seed).randint(0, MAX_ON_HAND)  # noqa: S311 - seeded demo data, not security


def stock_levels(asins: Iterable[str]) -> list[StockLevel]:
    return [StockLevel(w.id, asin, on_hand(asin, w.id)) for asin in asins for w in WAREHOUSES]


async def seed_inventory(catalog: CatalogRepository, inventory: InventoryRepository) -> int:
    """Seed stock for every priced product in the catalog; returns stock rows inserted.

    Unpriced listings can't be bought, so leaving them unstocked stops a shopper from seeing
    available units or holding stock for an item the cart refuses.
    """
    products = await catalog.get_many(await catalog.list_asins())
    priced = [asin for asin, product in products.items() if product.price is not None]
    return await inventory.seed(WAREHOUSES, stock_levels(priced))
