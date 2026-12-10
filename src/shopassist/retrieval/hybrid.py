"""Hybrid search in Qdrant: dense and BM25 candidates fused with Reciprocal Rank Fusion (RRF)."""

import asyncio
from collections.abc import Sequence
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from shopassist.domain.models import ReviewSnippet
from shopassist.domain.ports import Embedder, SparseEncoder

# The vector names ingestion writes (infra/qdrant.py). `retrieval` may not import `infra`, so
# they're repeated here; the integration tests search ingested points, so drift fails them.
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"


class QdrantHybridRetriever:
    """Searches the products and reviews collections (or their aliases).

    Each search takes the top `candidates` points by dense similarity and by BM25, then fuses
    the two lists with RRF. Filters go inside both prefetches: filtering only the fused list
    would return nothing when every top candidate fails the filter.
    """

    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder: Embedder,
        sparse: SparseEncoder,
        products_collection: str,
        reviews_collection: str,
        candidates: int,
    ) -> None:
        self._client = client
        self._embedder = embedder
        self._sparse = sparse
        self._products_collection = products_collection
        self._reviews_collection = reviews_collection
        self._candidates = candidates

    async def search_products(self, query: str, max_price: float | None = None) -> list[str]:
        # Unpriced products have no `price` field, so a price filter excludes them.
        price_filter = (
            None
            if max_price is None
            else models.Filter(
                must=[models.FieldCondition(key="price", range=models.Range(lte=max_price))]
            )
        )
        points = await self._search(self._products_collection, query, price_filter, ["asin"])
        return [_payload(point)["asin"] for point in points]

    async def search_reviews(self, query: str, asins: Sequence[str]) -> list[ReviewSnippet]:
        asin_filter = models.Filter(
            must=[models.FieldCondition(key="asin", match=models.MatchAny(any=list(asins)))]
        )
        points = await self._search(
            self._reviews_collection, query, asin_filter, ["asin", "rating", "title", "text"]
        )
        return [
            # reviews_v1 was ingested without titles; the default keeps it searchable until the
            # alias moves to a newer version.
            ReviewSnippet(
                payload["asin"], payload["rating"], payload.get("title", ""), payload["text"]
            )
            for payload in map(_payload, points)
        ]

    async def _search(
        self,
        collection: str,
        query: str,
        query_filter: models.Filter | None,
        payload_fields: list[str],
    ) -> list[models.ScoredPoint]:
        (dense,), sparse = await asyncio.gather(
            self._embedder.embed([query]), self._sparse.encode_query(query)
        )
        response = await self._client.query_points(
            collection,
            prefetch=[
                models.Prefetch(
                    query=dense, using=DENSE_VECTOR, filter=query_filter, limit=self._candidates
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=list(sparse.indices), values=list(sparse.values)
                    ),
                    using=SPARSE_VECTOR,
                    filter=query_filter,
                    limit=self._candidates,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=self._candidates,
            with_payload=payload_fields,
        )
        return response.points


# Qdrant types payloads as optional JSON; ingestion writes every field searched here.
def _payload(point: models.ScoredPoint) -> dict[str, Any]:
    return point.payload or {}
