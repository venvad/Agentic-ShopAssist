"""`app.rate_limits`: one fixed-window counter per user and window (spec §11)."""

from shopassist.domain.models import RateWindow
from shopassist.domain.ports import RateUnit
from shopassist.infra.db import Pool

# One statement, so concurrent requests can't lose a count. A request in a new window resets
# the row instead of adding one, so the table holds at most one row per user and window.
_HIT = """
INSERT INTO app.rate_limits (bucket_key, window_start, count)
VALUES (%(key)s, date_trunc(%(unit)s, now()), 1)
ON CONFLICT (bucket_key) DO UPDATE SET
  count = CASE WHEN app.rate_limits.window_start = EXCLUDED.window_start
               THEN app.rate_limits.count + 1 ELSE 1 END,
  window_start = EXCLUDED.window_start
RETURNING count,
  ceil(extract(epoch FROM window_start + ('1 ' || %(unit)s)::interval - now()))::int
    AS retry_after_s
"""


class RateLimitRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def hit(self, bucket_key: str, unit: RateUnit) -> RateWindow:
        async with self._pool.connection() as conn:
            (row,) = await (await conn.execute(_HIT, {"key": bucket_key, "unit": unit})).fetchall()
        return RateWindow(count=row["count"], retry_after_s=row["retry_after_s"])
