"""`catalog.products`: product details for display, carts and inventory."""

from collections.abc import Sequence

from shopassist.domain.models import Product
from shopassist.infra.db import Pool

_UPSERT = """
INSERT INTO catalog.products (asin, title, features, description, category, price, image_url,
                              avg_rating, rating_count, content_hash)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (asin) DO UPDATE SET
  title = EXCLUDED.title, features = EXCLUDED.features, description = EXCLUDED.description,
  category = EXCLUDED.category, price = EXCLUDED.price, image_url = EXCLUDED.image_url,
  avg_rating = EXCLUDED.avg_rating, rating_count = EXCLUDED.rating_count,
  content_hash = EXCLUDED.content_hash, updated_at = now()
WHERE catalog.products.content_hash <> EXCLUDED.content_hash
"""

_SELECT_MANY = """
SELECT asin, title, features, description, category, price, image_url,
       avg_rating::float8 AS avg_rating, rating_count, content_hash
FROM catalog.products WHERE asin = ANY(%s)
"""


class CatalogRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def upsert_many(self, products: Sequence[Product]) -> int:
        """Insert new products and update changed ones; returns the number of rows written.

        Rows whose `content_hash` is unchanged are left alone.
        """
        params = [
            (
                p.asin,
                p.title,
                list(p.features),
                p.description,
                p.category,
                p.price,
                p.image_url,
                p.avg_rating,
                p.rating_count,
                p.content_hash,
            )
            for p in products
        ]
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.executemany(_UPSERT, params)
            return cur.rowcount

    async def get_many(self, asins: Sequence[str]) -> dict[str, Product]:
        """Fetch products in one query, keyed in the order requested; unknown ASINs are skipped."""
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(_SELECT_MANY, (list(asins),))).fetchall()
        by_asin = {
            row["asin"]: Product(**{**row, "features": tuple(row["features"])}) for row in rows
        }
        return {asin: by_asin[asin] for asin in asins if asin in by_asin}

    async def list_asins(self) -> list[str]:
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute("SELECT asin FROM catalog.products ORDER BY asin")
            ).fetchall()
        return [row["asin"] for row in rows]
