"""Ingestion runs (spec §7): catalog rows into Postgres, embeddings into versioned collections."""

import asyncio
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import structlog
from qdrant_client import AsyncQdrantClient

from shopassist.config import Settings
from shopassist.domain.models import Product
from shopassist.domain.ports import Embedder, SparseEncoder
from shopassist.infra import qdrant
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.ingestion.loaders import (
    Review,
    load_products,
    load_reviews,
    product_text,
    review_text,
)
from shopassist.retrieval.embedder import EMBEDDING_DIM

log = structlog.get_logger()

EMBED_BATCH = 100
# text-embedding-3-small list price; about 4 characters per token for English text.
USD_PER_MILLION_TOKENS = 0.02
CHARS_PER_TOKEN = 4


class CollectionNotFoundError(LookupError):
    """An alias switch named a version whose collections haven't been ingested."""


@dataclass(frozen=True, slots=True)
class IngestDeps:
    catalog: CatalogRepository
    qdrant: AsyncQdrantClient
    embedder: Embedder
    sparse: SparseEncoder


@dataclass(frozen=True, slots=True)
class _Doc:
    point_id: str
    text: str
    payload: dict[str, object]


async def ingest(
    deps: IngestDeps, settings: Settings, version: int, products_path: Path, reviews_path: Path
) -> dict[str, object]:
    """Load the product set named by the reviews file into the catalog and `*_v{version}`.

    Points are upserted by deterministic ID, so re-running a version never adds duplicates.
    Aliases are created pointing at this version only if they don't exist yet; moving them is
    `switch_aliases`, run after the retrieval eval passes.
    """
    started = time.monotonic()
    rejected_reviews: Counter[str] = Counter()
    rejected_products: Counter[str] = Counter()
    review_set = await asyncio.to_thread(
        load_reviews, reviews_path, settings.ingest.max_reviews_per_product, rejected_reviews
    )
    product_set = await asyncio.to_thread(
        load_products, products_path, rejected_products, review_set.by_product.keys()
    )
    products = product_set.products
    not_found = review_set.by_product.keys() - product_set.seen
    if not_found:
        rejected_products["not_in_products_file"] += len(not_found)
    reviews = [r for asin in products for r in review_set.by_product[asin]]
    capped_total = sum(len(group) for group in review_set.by_product.values())

    written = await deps.catalog.upsert_many(list(products.values()))

    product_docs = [_product_doc(p) for p in products.values()]
    review_docs = [_review_doc(r) for r in reviews]
    collections = {
        settings.qdrant.products_alias: (
            qdrant.versioned(settings.qdrant.products_alias, version),
            product_docs,
            qdrant.PRODUCT_INDEXES,
        ),
        settings.qdrant.reviews_alias: (
            qdrant.versioned(settings.qdrant.reviews_alias, version),
            review_docs,
            qdrant.REVIEW_INDEXES,
        ),
    }
    points: dict[str, int] = {}
    for collection, docs, indexes in collections.values():
        await qdrant.ensure_collection(deps.qdrant, collection, EMBEDDING_DIM, indexes)
        await _index(deps, collection, docs)
        points[collection] = await qdrant.count_points(deps.qdrant, collection)
    new_aliases = {
        alias: collection
        for alias, (collection, _, _) in collections.items()
        if await qdrant.alias_target(deps.qdrant, alias) is None
    }
    if new_aliases:
        await qdrant.point_aliases(deps.qdrant, new_aliases)

    embedded_chars = sum(len(doc.text) for doc in (*product_docs, *review_docs))
    return {
        "version": version,
        "read": {"products": product_set.read, "reviews": review_set.read},
        "rejected": {
            "products": dict(sorted(rejected_products.items())),
            "reviews": dict(sorted(rejected_reviews.items())),
        },
        "products": len(products),
        "unpriced_products": sum(p.price is None for p in products.values()),
        "reviews": {
            "kept": len(reviews),
            "capped": review_set.capped,
            "duplicate": review_set.duplicates,
            "dropped_no_product": capped_total - len(reviews),
        },
        "catalog": {"written": written, "unchanged": len(products) - written},
        "embedded": {"products": len(product_docs), "reviews": len(review_docs)},
        "points": points,
        # int8-quantized dense vectors held in RAM: one byte per dimension per point.
        "vector_memory_mb_est": {
            name: round(count * EMBEDDING_DIM / 1e6, 2) for name, count in points.items()
        },
        "aliases_created": list(new_aliases),
        "duration_s": round(time.monotonic() - started, 2),
        "estimated_cost_usd": round(
            embedded_chars / CHARS_PER_TOKEN * USD_PER_MILLION_TOKENS / 1e6, 4
        ),
    }


async def ingest_catalog(catalog: CatalogRepository, products_path: Path) -> dict[str, object]:
    """Upsert every valid product row into the catalog: no review-based product set, no Qdrant."""
    started = time.monotonic()
    rejected: Counter[str] = Counter()
    product_set = await asyncio.to_thread(load_products, products_path, rejected)
    written = await catalog.upsert_many(list(product_set.products.values()))
    return {
        "read": {"products": product_set.read},
        "rejected": {"products": dict(sorted(rejected.items()))},
        "products": len(product_set.products),
        "catalog": {"written": written, "unchanged": len(product_set.products) - written},
        "duration_s": round(time.monotonic() - started, 2),
    }


async def switch_aliases(
    client: AsyncQdrantClient, settings: Settings, version: int
) -> dict[str, str]:
    """Point both aliases at `*_v{version}` in one atomic request.

    Raises `CollectionNotFoundError` if either collection is missing; nothing changes then.
    """
    targets = {
        alias: qdrant.versioned(alias, version)
        for alias in (settings.qdrant.products_alias, settings.qdrant.reviews_alias)
    }
    missing = [c for c in targets.values() if not await client.collection_exists(c)]
    if missing:
        msg = f"collections not found: {', '.join(missing)}; run `shopassist ingest` first"
        raise CollectionNotFoundError(msg)
    await qdrant.point_aliases(client, targets)
    return targets


async def _index(deps: IngestDeps, collection: str, docs: Sequence[_Doc]) -> None:
    for number, batch in enumerate(batched(docs, EMBED_BATCH, strict=False), start=1):
        texts = [doc.text for doc in batch]
        dense, sparse = await asyncio.gather(
            deps.embedder.embed(texts), deps.sparse.encode_documents(texts)
        )
        points = [
            qdrant.build_point(doc.point_id, d, s, doc.payload)
            for doc, d, s in zip(batch, dense, sparse, strict=True)
        ]
        await deps.qdrant.upsert(collection, points=points, wait=True)
        log.info("ingest.batch_indexed", collection=collection, batch=number, points=len(points))


def _product_doc(product: Product) -> _Doc:
    payload: dict[str, object] = {
        "asin": product.asin,
        "avg_rating": product.avg_rating,
        "content_hash": product.content_hash,
    }
    # Omitted rather than null, so a `price <= max` filter naturally excludes unpriced products.
    if product.category is not None:
        payload["category"] = product.category
    if product.price is not None:
        payload["price"] = float(product.price)
    return _Doc(
        str(uuid5(NAMESPACE_URL, f"product:{product.asin}")), product_text(product), payload
    )


def _review_doc(review: Review) -> _Doc:
    payload: dict[str, object] = {
        "asin": review.asin,
        "rating": review.rating,
        "review_id": review.review_id,
        "text": review.text,
        "content_hash": review.content_hash,
    }
    return _Doc(
        str(uuid5(NAMESPACE_URL, f"review:{review.review_id}")), review_text(review), payload
    )
