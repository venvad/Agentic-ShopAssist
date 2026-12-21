"""In-memory stand-ins for the ports in `shopassist.domain.ports`."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from shopassist.domain.errors import Conflict, NotInCart
from shopassist.domain.inventory import RESERVATION_TTL, allocate
from shopassist.domain.models import (
    Cart,
    CartItem,
    LineItem,
    Product,
    Reservation,
    ReviewSnippet,
    quantities,
)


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
        self.add_calls = 0
        self.additions: set[tuple[str, str]] = set()  # (user, idempotency key)

    async def get(self, user_id: str) -> Cart:
        lines = self.lines.get(user_id, {})
        return Cart(tuple(CartItem(a, self.titles[a], q, p) for a, (q, p) in lines.items()))

    async def add(
        self,
        user_id: str,
        items: Sequence[LineItem],
        unit_prices: Mapping[str, Decimal],
        *,
        idempotency_key: str | None = None,
    ) -> None:
        self.add_calls += 1
        if idempotency_key is not None:
            if (user_id, idempotency_key) in self.additions:
                return
            self.additions.add((user_id, idempotency_key))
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
    """In-memory `InventoryStore`: reservations move items out of `carts` and deplete stock."""

    def __init__(
        self, stock: dict[str, dict[str, int]], carts: FakeCartStore | None = None
    ) -> None:
        self.stock = {asin: dict(warehouses) for asin, warehouses in stock.items() if warehouses}
        self._carts = carts if carts is not None else FakeCartStore([])
        self.reservations: dict[str, tuple[str, list[Reservation]]] = {}  # key -> (user, rows)

    async def get_availability(self, asins: Sequence[str]) -> dict[str, dict[str, int]]:
        now = datetime.now(UTC)
        available = {a: dict(self.stock[a]) for a in dict.fromkeys(asins) if a in self.stock}
        for _, rows in self.reservations.values():
            for row in rows:
                if row.expires_at > now and row.warehouse_id in available.get(row.asin, {}):
                    available[row.asin][row.warehouse_id] -= row.quantity
        return available

    async def list_reservations(self, user_id: str) -> list[Reservation]:
        now = datetime.now(UTC)
        held = [
            row
            for owner, rows in self.reservations.values()
            if owner == user_id
            for row in rows
            if row.expires_at > now
        ]
        return sorted(held, key=lambda r: (r.expires_at, r.asin, r.warehouse_id))

    async def reserve(
        self,
        user_id: str,
        idempotency_key: str,
        items: Sequence[LineItem],
        *,
        ttl: timedelta = RESERVATION_TTL,
    ) -> list[Reservation]:
        requested = quantities(items)
        if idempotency_key in self.reservations:
            owner, rows = self.reservations[idempotency_key]
            if owner != user_id or quantities(rows) != requested:
                msg = "this reservation key belongs to another user or order"
                raise Conflict(msg)
            return rows
        lines = self._carts.lines.get(user_id, {})
        for asin, quantity in requested.items():
            held_in_cart = lines[asin][0] if asin in lines else 0
            if held_in_cart < quantity:
                raise NotInCart(asin, quantity, held_in_cart)
        available = await self.get_availability(list(requested))
        allocations = sorted(allocate(items, available), key=lambda a: (a.warehouse_id, a.asin))
        expires_at = datetime.now(UTC) + ttl
        rows = [
            Reservation(uuid4(), a.warehouse_id, a.asin, a.quantity, expires_at)
            for a in allocations
        ]
        for asin, quantity in requested.items():
            held_in_cart, price = lines[asin]
            if held_in_cart > quantity:
                lines[asin] = (held_in_cart - quantity, price)
            else:
                del lines[asin]
        self.reservations[idempotency_key] = (user_id, rows)
        return rows
