"""Product and review search, and catalog lookups, for the agents (spec §8)."""

from collections.abc import Sequence

from shopassist.domain.models import Product, ReviewSnippet
from shopassist.domain.ports import CatalogReader, Reranker, SearchIndex

RERANK_DOCUMENT_CHARS = 1000


class CatalogService:
    def __init__(
        self,
        index: SearchIndex,
        catalog: CatalogReader,
        reranker: Reranker,
        *,
        rerank_reviews: bool = False,
    ) -> None:
        self._index = index
        self._catalog = catalog
        self._reranker = reranker
        self._rerank_reviews = rerank_reviews

    async def search_products(
        self, query: str, top_k: int = 5, max_price: float | None = None
    ) -> list[Product]:
        """Find the `top_k` products that best match a shopper's query, best first.

        Hybrid search finds the candidates, one catalog query loads their details, and the
        reranker orders them by their text, which lives in Postgres rather than in Qdrant.
        """
        asins = await self._index.search_products(query, max_price)
        products = list((await self._catalog.get_many(asins)).values())
        ranking = await self._reranker.rerank(query, [rerank_document(p) for p in products], top_k)
        return [products[i] for i in ranking]

    async def search_reviews(
        self, query: str, asins: Sequence[str], top_k: int = 5
    ) -> list[ReviewSnippet]:
        """Find the `top_k` reviews of the given products that best match the query.

        Reviews are only reranked when configured: they're already scoped to a few products.
        """
        reviews = await self._index.search_reviews(query, asins)
        if not self._rerank_reviews:
            return reviews[:top_k]
        ranking = await self._reranker.rerank(query, [r.text for r in reviews], top_k)
        return [reviews[i] for i in ranking]

    async def get_many(self, asins: Sequence[str]) -> dict[str, Product]:
        """Look products up by ASIN in one query; agents reach the catalog only through here."""
        return await self._catalog.get_many(asins)


def rerank_document(product: Product) -> str:
    """The text the reranker scores: title, features and description, cut to 1,000 characters.

    Descriptions are often empty in this dataset, so the features carry most of the text.
    """
    parts = (product.title, "; ".join(product.features), product.description or "")
    return "\n\n".join(part for part in parts if part)[:RERANK_DOCUMENT_CHARS]
