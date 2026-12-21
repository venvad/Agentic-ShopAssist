"""Ports implemented by `retrieval` and `infra` so `domain`, `services` and `api` stay decoupled."""

from collections.abc import Mapping, Sequence
from datetime import timedelta
from decimal import Decimal
from typing import Literal, Protocol
from uuid import UUID

from shopassist.domain.inventory import RESERVATION_TTL
from shopassist.domain.models import (
    Cart,
    LineItem,
    Product,
    RateWindow,
    Reservation,
    ReviewSnippet,
    SparseVector,
    Thread,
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


class CartStore(Protocol):
    async def get(self, user_id: str) -> Cart:
        """The user's active cart; empty if they have none."""
        ...

    async def add(
        self,
        user_id: str,
        items: Sequence[LineItem],
        unit_prices: Mapping[str, Decimal],
        *,
        idempotency_key: str | None = None,
    ) -> None:
        """Add items to the active cart (creating it), increasing the quantity of existing lines.

        A repeated `idempotency_key` adds nothing.
        """
        ...

    async def remove(self, user_id: str, asin: str, quantity: int | None) -> bool:
        """Remove `quantity` units of a product from the active cart, or its whole line when
        `quantity` is None or at least what the cart holds. False if it wasn't in the cart.
        """
        ...


class InventoryStore(Protocol):
    async def get_availability(self, asins: Sequence[str]) -> dict[str, dict[str, int]]:
        """Units available per warehouse for each stocked ASIN; unstocked ASINs are omitted.

        Active reservations count as taken.
        """
        ...

    async def list_reservations(self, user_id: str) -> list[Reservation]:
        """Unexpired active reservations held by `user_id`, soonest expiry first."""
        ...

    async def reserve(
        self,
        user_id: str,
        idempotency_key: str,
        items: Sequence[LineItem],
        *,
        ttl: timedelta = RESERVATION_TTL,
    ) -> list[Reservation]:
        """Move `items` from the shopper's active cart into stock reservations, all or nothing.

        Raises `NotInCart` if the cart holds fewer units than requested, or `InsufficientStock`
        if warehouses can't fill every line. A repeated key returns the original reservations.
        """
        ...


class ThreadStore(Protocol):
    async def create(self, thread_id: UUID, user_id: str) -> Thread: ...

    async def get(self, thread_id: UUID) -> Thread | None: ...

    async def acquire_lease(
        self, thread_id: UUID, user_id: str, owner: UUID, ttl: timedelta
    ) -> bool:
        """Take the run lease unless an unexpired one is held; False if it is."""
        ...

    async def renew_lease(self, thread_id: UUID, owner: UUID, ttl: timedelta) -> bool:
        """Extend the lease if `owner` still holds it; False if it was lost."""
        ...

    async def release_lease(self, thread_id: UUID, owner: UUID) -> None:
        """Clear the lease only if `owner` still holds it."""
        ...


class UserStore(Protocol):
    async def get_password_hash(self, username: str) -> str | None: ...

    async def create(self, username: str, password_hash: str) -> bool:
        """Register a user; False if the username was already taken."""
        ...


type RateUnit = Literal["minute", "day"]  # the length of a rate-limit window


class RateLimitStore(Protocol):
    async def hit(self, bucket_key: str, unit: RateUnit) -> RateWindow:
        """Count one request in the bucket's current window."""
        ...
