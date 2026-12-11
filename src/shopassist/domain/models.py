"""Internal value objects shared across layers."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID


@dataclass(frozen=True, slots=True)
class Product:
    """A catalog product as stored in Postgres; `price` is None when it can't be bought."""

    asin: str
    title: str
    features: tuple[str, ...]
    description: str | None
    category: str | None
    price: Decimal | None
    image_url: str | None
    avg_rating: float | None
    rating_count: int | None
    content_hash: str


@dataclass(frozen=True, slots=True)
class ReviewSnippet:
    """A review returned by search, as stored in the reviews index."""

    asin: str
    rating: float
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class SparseVector:
    """Sparse term weights: `indices[i]` carries weight `values[i]`."""

    indices: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Warehouse:
    id: str
    name: str
    location: str


@dataclass(frozen=True, slots=True)
class StockLevel:
    warehouse_id: str
    asin: str
    on_hand: int


@dataclass(frozen=True, slots=True)
class LineItem:
    """A quantity of one product, as requested for a cart or a reservation."""

    asin: str
    quantity: int


@dataclass(frozen=True, slots=True)
class CartItem:
    asin: str
    title: str
    quantity: int
    unit_price: Decimal  # from the catalog when added, never from the model


@dataclass(frozen=True, slots=True)
class Cart:
    items: tuple[CartItem, ...]

    @property
    def total(self) -> Decimal:
        return sum((item.unit_price * item.quantity for item in self.items), Decimal(0))


@dataclass(frozen=True, slots=True)
class Allocation:
    """Units of one product taken from one warehouse."""

    warehouse_id: str
    asin: str
    quantity: int


@dataclass(frozen=True, slots=True)
class Reservation:
    id: UUID
    warehouse_id: str
    asin: str
    quantity: int
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class Thread:
    """A conversation; its messages live in the agent checkpoints, keyed by `id`."""

    id: UUID
    user_id: str
    last_active_at: datetime


@dataclass(frozen=True, slots=True)
class RateWindow:
    """A rate-limit bucket after counting one more request."""

    count: int
    retry_after_s: int  # until the window resets


def quantities(items: Iterable[LineItem | Reservation]) -> dict[str, int]:
    """Total units per product, independent of line order or warehouse splits."""
    totals: dict[str, int] = {}
    for item in items:
        totals[item.asin] = totals.get(item.asin, 0) + item.quantity
    return totals
