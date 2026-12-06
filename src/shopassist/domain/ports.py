"""Interfaces implemented by `retrieval` and `infra`, each with a real and an offline fake."""

from collections.abc import Sequence
from typing import Protocol

from shopassist.domain.models import Product, ReviewSnippet, SparseVector


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one dense vector per text, in input order."""
        ...


class SparseEncoder(Protocol):
    async def encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """Return one sparse vector per document, in input order."""
        ...

    async def encode_query(self, text: str) -> SparseVector:
        """Return the sparse vector to search with."""
        ...


class SearchIndex(Protocol):
    async def search_products(self, query: str, max_price: float | None = None) -> list[str]:
        """Return the ASINs of the best-matching products, best first."""
        ...

    async def search_reviews(self, query: str, asins: Sequence[str]) -> list[ReviewSnippet]:
        """Return the best-matching reviews of the given products, best first."""
        ...


class Reranker(Protocol):
    async def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[int]:
        """Return the indices of the `top_k` documents most relevant to `query`, best first."""
        ...


class CatalogReader(Protocol):
    async def get_many(self, asins: Sequence[str]) -> dict[str, Product]:
        """Return products keyed in the order requested; unknown ASINs are skipped."""
        ...
