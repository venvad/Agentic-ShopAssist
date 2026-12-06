"""Interfaces implemented by `retrieval` and `infra`, each with a real and an offline fake."""

from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from decimal import Decimal
from typing import Protocol

from shopassist.domain.models import (
    Allocation,
    Cart,
    LineItem,
    Product,
    Reservation,
    ReviewSnippet,
    SparseVector,
)


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SparseEncoder(Protocol):
    async def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]: ...

    async def encode_query(self, text: str) -> SparseVector: ...


class SearchIndex(Protocol):
    async def search_products(self, query: str, max_price: float | None = None) -> list[str]: ...

    async def search_reviews(self, query: str, asins: Sequence[str]) -> list[ReviewSnippet]: ...


class Reranker(Protocol):
    async def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[int]:
        """Indices into `documents` of the `top_k` best matches, best first."""
        ...


class CatalogReader(Protocol):
    async def get_many(self, asins: Sequence[str]) -> dict[str, Product]:
        """Products keyed in the order requested; unknown ASINs are omitted."""
        ...


# Units available per product and warehouse: {asin: {warehouse_id: units}}.
type StockAvailability = Mapping[str, Mapping[str, int]]
# Decides which warehouses fill each line; runs while the stock rows are locked.
type AllocationPolicy = Callable[[Sequence[LineItem], StockAvailability], list[Allocation]]


class CartStore(Protocol):
    async def get(self, user_id: str) -> Cart:
        """The user's active cart; empty if they have none."""
        ...

    async def add(
        self, user_id: str, items: Sequence[LineItem], unit_prices: Mapping[str, Decimal]
    ) -> None:
        """Add items to the active cart (creating it), increasing the quantity of existing lines."""
        ...

    async def remove(self, user_id: str, asin: str) -> bool:
        """Remove a product's line from the active cart; False if it wasn't there."""
        ...


class InventoryStore(Protocol):
    async def get_availability(self, asins: Sequence[str]) -> dict[str, dict[str, int]]:
        """Units available per warehouse for each stocked ASIN; unstocked ASINs are omitted."""
        ...

    async def reserve(
        self,
        user_id: str,
        idempotency_key: str,
        items: Sequence[LineItem],
        allocate: AllocationPolicy,
        ttl: timedelta,
    ) -> list[Reservation]:
        """Reserve every line or nothing; a repeated key returns the original reservations."""
        ...
