"""`catalog.products`: product details for display, carts and inventory."""

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from psycopg import AsyncCursor

from shopassist.domain.errors import Conflict
from shopassist.domain.models import Product
from shopassist.infra.db import Pool

_UPSERT = """
INSERT INTO catalog.products AS p (asin, title, features, description, category, price,
                                   image_url, avg_rating, rating_count)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (asin) DO UPDATE SET
  title = EXCLUDED.title, features = EXCLUDED.features, description = EXCLUDED.description,
  category = EXCLUDED.category, price = EXCLUDED.price, image_url = EXCLUDED.image_url,
  avg_rating = EXCLUDED.avg_rating, rating_count = EXCLUDED.rating_count,
  updated_at = now()
WHERE (p.title, p.features, p.description, p.category, p.price, p.image_url,
       p.avg_rating, p.rating_count)
  IS DISTINCT FROM (EXCLUDED.title, EXCLUDED.features, EXCLUDED.description, EXCLUDED.category,
                    EXCLUDED.price, EXCLUDED.image_url, EXCLUDED.avg_rating, EXCLUDED.rating_count)
"""

_SELECT_MANY = """
SELECT asin, title, features, description, category, price, image_url,
       avg_rating::float8 AS avg_rating, rating_count
FROM catalog.products WHERE asin = ANY(%s)
"""


class CatalogRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def upsert_many(self, products: Sequence[Product]) -> int:
        """Return the number of products inserted or changed, including metadata updates."""
        if not products:
            return 0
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
            )
            for p in products
        ]
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.executemany(_UPSERT, params)
            return cur.rowcount

    async def get_many(self, asins: Sequence[str]) -> dict[str, Product]:
        """Fetch products in one query, keyed in the order requested; unknown ASINs are skipped."""
        if not asins:
            return {}
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(_SELECT_MANY, (list(asins),))).fetchall()
        by_asin = {row["asin"]: _to_product(row) for row in rows}
        return {asin: by_asin[asin] for asin in asins if asin in by_asin}

    async def list_asins(self) -> list[str]:
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute("SELECT asin FROM catalog.products ORDER BY asin")
            ).fetchall()
        return [row["asin"] for row in rows]


# psycopg's dict_row factory types row values as dict[str, Any].
def _to_product(row: dict[str, Any]) -> Product:
    return Product(
        asin=row["asin"],
        title=row["title"],
        features=tuple(row["features"]),
        description=row["description"],
        category=row["category"],
        price=row["price"],
        image_url=row["image_url"],
        avg_rating=row["avg_rating"],
        rating_count=row["rating_count"],
    )


async def verify_prices(
    cur: AsyncCursor[dict[str, Any]], prices: Mapping[str, Decimal | None]
) -> None:
    """Keep the quoted catalog rows stable until the write commits."""
    await cur.execute(
        "SELECT asin, price FROM catalog.products WHERE asin = ANY(%s) ORDER BY asin FOR SHARE",
        (list(prices),),
    )
    current = {row["asin"]: row["price"] for row in await cur.fetchall()}
    if any(current.get(asin) != price for asin, price in prices.items()):
        msg = "Prices changed. Request fresh approval."
        raise Conflict(msg)
