"""Interfaces implemented by `retrieval` and `infra`, each with a real and an offline fake."""

from collections.abc import Sequence
from typing import Protocol

from shopassist.domain.models import Product, ReviewSnippet, SparseVector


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
