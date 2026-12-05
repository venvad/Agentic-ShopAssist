"""Internal value objects shared across layers."""

from dataclasses import dataclass
from decimal import Decimal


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
