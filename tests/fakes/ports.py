"""In-memory stand-ins for the ports in `shopassist.domain.ports`."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from shopassist.domain.errors import Conflict
from shopassist.domain.models import (
    Cart,
    CartItem,
    LineItem,
    Product,
    Reservation,
    ReviewSnippet,
    quantities,
)
from shopassist.domain.ports import AllocationPolicy


def make_product(asin: str, title: str, price: str | None = "99.00") -> Product:
    return Product(
        asin=asin,
        title=title,
        features=("Bluetooth 5.3", "30 hour battery"),
        description=None,
        category="All Electronics",
        price=Decimal(price) if price is not None else None,
        image_url=None,
        avg_rating=4.5,
        rating_count=120,
        content_hash="hash",
    )


class FakeIndex:
    """Returns the same products for every query, and the reviews of the requested products."""

    def __init__(self, asins: list[str], reviews: Sequence[ReviewSnippet] = ()) -> None:
        self.asins = asins
        self.reviews = list(reviews)
        self.product_queries: list[tuple[str, float | None]] = []

    async def search_products(self, query: str, max_price: float | None = None) -> list[str]:
        self.product_queries.append((query, max_price))
        return self.asins

    async def search_reviews(self, query: str, asins: Sequence[str]) -> list[ReviewSnippet]:
        return [r for r in self.reviews if r.asin in asins]


class FakeCatalog:
    def __init__(self, products: list[Product]) -> None:
        self.products = {p.asin: p for p in products}
        self.lookups: list[list[str]] = []

    async def get_many(self, asins: Sequence[str]) -> dict[str, Product]:
        self.lookups.append(list(asins))
        return {a: self.products[a] for a in asins if a in self.products}


class FakeCartStore:
    """Carts per user, with titles from the given products."""

    def __init__(self, products: list[Product]) -> None:
        self.titles = {p.asin: p.title for p in products}
        self.lines: dict[str, dict[str, tuple[int, Decimal]]] = {}  # user -> asin -> (qty, price)
        self.additions: dict[tuple[str, str], dict[str, int]] = {}
        self.add_calls = 0

    async def get(self, user_id: str) -> Cart:
        lines = self.lines.get(user_id, {})
        return Cart(tuple(CartItem(a, self.titles[a], q, p) for a, (q, p) in lines.items()))

    async def was_added(self, user_id: str, key: str, requested: Mapping[str, int]) -> bool:
        existing = self.additions.get((user_id, key))
        if existing is not None and existing != requested:
            msg = "this cart key belongs to another order"
            raise Conflict(msg)
        return existing is not None

    async def add(
        self,
        user_id: str,
        items: Sequence[LineItem],
        unit_prices: Mapping[str, Decimal],
        idempotency_key: str | None = None,
    ) -> None:
        if idempotency_key:
            if await self.was_added(user_id, idempotency_key, quantities(items)):
                return
            self.additions[user_id, idempotency_key] = quantities(items)
        self.add_calls += 1
        lines = self.lines.setdefault(user_id, {})
        for item in items:
            quantity = lines.get(item.asin, (0, Decimal(0)))[0] + item.quantity
            lines[item.asin] = (quantity, unit_prices[item.asin])

    async def remove(self, user_id: str, asin: str, quantity: int | None) -> bool:
        lines = self.lines.get(user_id, {})
        if asin not in lines:
            return False
        held, price = lines[asin]
        if quantity is not None and quantity < held:
            lines[asin] = (held - quantity, price)
        else:
            del lines[asin]
        return True


class FakeInventoryStore:
    """In-memory `InventoryStore`: active holds reduce availability, matching Postgres."""

    def __init__(self, stock: dict[str, dict[str, int]]) -> None:
        self.stock = {asin: dict(warehouses) for asin, warehouses in stock.items() if warehouses}
        self.reservations: dict[str, tuple[str, list[Reservation]]] = {}  # key -> (user, rows)

    async def get_availability(
        self, asins: Sequence[str], excluding_user: str | None = None
    ) -> dict[str, dict[str, int]]:
        now = datetime.now(UTC)
        available = {a: dict(self.stock[a]) for a in dict.fromkeys(asins) if a in self.stock}
        for owner, rows in self.reservations.values():
            if excluding_user is not None and owner == excluding_user:
                continue
            for row in rows:
                if row.expires_at > now and row.warehouse_id in available.get(row.asin, {}):
                    available[row.asin][row.warehouse_id] -= row.quantity
        return available

    async def reserve(
        self,
        user_id: str,
        idempotency_key: str,
        items: Sequence[LineItem],
        allocate: AllocationPolicy,
        ttl: timedelta,
        *,
        approved_prices: Mapping[str, Decimal | None] | None = None,
    ) -> list[Reservation]:
        if idempotency_key in self.reservations:
            owner, rows = self.reservations[idempotency_key]
            if owner != user_id or quantities(rows) != quantities(items):
                msg = "this reservation key belongs to another user or order"
                raise Conflict(msg)
            return rows
        available = await self.get_availability([item.asin for item in items])
        allocations = sorted(allocate(items, available), key=lambda a: (a.warehouse_id, a.asin))
        expires_at = datetime.now(UTC) + ttl
        rows = [
            Reservation(uuid4(), a.warehouse_id, a.asin, a.quantity, expires_at)
            for a in allocations
        ]
        self.reservations[idempotency_key] = (user_id, rows)
        return rows
