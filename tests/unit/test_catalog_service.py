from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal

from shopassist.domain.models import Product, ReviewSnippet
from shopassist.services.catalog_service import (
    RERANK_DOCUMENT_CHARS,
    CatalogService,
    rerank_document,
)

HEADPHONES = Product(
    asin="B0TEST0001",
    title="Voltix AX-210 Headphones",
    features=("Noise cancelling", "40 hour battery"),
    description="Over-ear headphones.",
    category="All Electronics",
    price=Decimal("129.99"),
    image_url=None,
    avg_rating=4.2,
    rating_count=10,
    content_hash="h1",
)
EARBUDS = replace(HEADPHONES, asin="B0TEST0002", title="Voltix AX-90 Earbuds", description=None)
CABLE = replace(HEADPHONES, asin="B0TEST0003", title="USB-C Cable", features=())
REVIEWS = [
    ReviewSnippet("B0TEST0001", 5.0, "Great noise cancelling"),
    ReviewSnippet("B0TEST0001", 2.0, "Battery died fast"),
    ReviewSnippet("B0TEST0001", 4.0, "Comfortable"),
]


class FakeIndex:
    def __init__(self, asins: list[str]) -> None:
        self.asins = asins
        self.product_queries: list[tuple[str, float | None]] = []

    async def search_products(self, query: str, max_price: float | None = None) -> list[str]:
        self.product_queries.append((query, max_price))
        return self.asins

    async def search_reviews(self, query: str, asins: Sequence[str]) -> list[ReviewSnippet]:
        return [r for r in REVIEWS if r.asin in asins]


class FakeCatalog:
    def __init__(self, products: list[Product]) -> None:
        self.products = {p.asin: p for p in products}
        self.lookups: list[list[str]] = []

    async def get_many(self, asins: Sequence[str]) -> dict[str, Product]:
        self.lookups.append(list(asins))
        return {a: self.products[a] for a in asins if a in self.products}


class ReversingReranker:
    def __init__(self) -> None:
        self.documents: list[str] = []

    async def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[int]:
        self.documents = list(documents)
        return list(reversed(range(len(documents))))[:top_k]


def _service(
    index: FakeIndex, catalog: FakeCatalog, *, rerank_reviews: bool = False
) -> tuple[CatalogService, ReversingReranker]:
    reranker = ReversingReranker()
    return CatalogService(index, catalog, reranker, rerank_reviews=rerank_reviews), reranker


async def test_search_products_reranks_candidates_loaded_in_one_lookup() -> None:
    index = FakeIndex(["B0TEST0001", "B0UNKNOWN0", "B0TEST0002", "B0TEST0003"])
    catalog = FakeCatalog([HEADPHONES, EARBUDS, CABLE])
    service, reranker = _service(index, catalog)

    products = await service.search_products("headphones", top_k=2, max_price=150.0)

    assert products == [CABLE, EARBUDS]
    assert index.product_queries == [("headphones", 150.0)]
    assert catalog.lookups == [["B0TEST0001", "B0UNKNOWN0", "B0TEST0002", "B0TEST0003"]]
    # The ASIN missing from Postgres is skipped before reranking.
    assert reranker.documents == [rerank_document(p) for p in (HEADPHONES, EARBUDS, CABLE)]


async def test_search_reviews_keeps_the_search_order_unless_reviews_are_reranked() -> None:
    plain, _ = _service(FakeIndex([]), FakeCatalog([]))
    reranked, reranker = _service(FakeIndex([]), FakeCatalog([]), rerank_reviews=True)

    assert await plain.search_reviews("battery", ["B0TEST0001"], top_k=2) == REVIEWS[:2]
    assert await reranked.search_reviews("battery", ["B0TEST0001"], top_k=2) == [
        REVIEWS[2],
        REVIEWS[1],
    ]
    assert reranker.documents == [r.text for r in REVIEWS]


async def test_get_many_reads_the_catalog() -> None:
    service, _ = _service(FakeIndex([]), FakeCatalog([HEADPHONES]))

    assert await service.get_many(["B0TEST0001", "B0UNKNOWN0"]) == {"B0TEST0001": HEADPHONES}


def test_rerank_document_joins_title_features_and_description() -> None:
    assert rerank_document(HEADPHONES) == (
        "Voltix AX-210 Headphones\n\nNoise cancelling; 40 hour battery\n\nOver-ear headphones."
    )
    assert rerank_document(replace(CABLE, description=None)) == "USB-C Cable"


def test_rerank_document_is_cut_to_the_character_limit() -> None:
    long_product = replace(HEADPHONES, description="x" * 5000)

    assert len(rerank_document(long_product)) == RERANK_DOCUMENT_CHARS
