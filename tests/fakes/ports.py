"""In-memory stand-ins for the search index and catalog ports."""

from collections.abc import Sequence
from decimal import Decimal

from shopassist.domain.models import Product, ReviewSnippet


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
