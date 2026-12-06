"""`app.threads`: conversation ownership and the fenced run lease (spec §11)."""

from datetime import timedelta
from typing import Any
from uuid import UUID

from shopassist.domain.models import Thread
from shopassist.infra.db import Pool

_INSERT = """
INSERT INTO app.threads (id, user_id) VALUES (%s, %s)
RETURNING id, user_id, last_active_at
"""

_SELECT = "SELECT id, user_id, last_active_at FROM app.threads WHERE id = %s"

# An expired lease can be taken over: its run is dead or about to be cancelled.
_ACQUIRE = """
UPDATE app.threads
SET run_lease_until = now() + %s, run_lease_owner = %s, last_active_at = now()
WHERE id = %s AND user_id = %s AND (run_lease_until IS NULL OR run_lease_until < now())
RETURNING id
"""

# Both are fenced by the owner, so a run whose lease was taken over can't touch the new one.
_RENEW = """
UPDATE app.threads SET run_lease_until = now() + %s
WHERE id = %s AND run_lease_owner = %s
"""

_RELEASE = """
UPDATE app.threads SET run_lease_until = NULL, run_lease_owner = NULL
WHERE id = %s AND run_lease_owner = %s
"""


class ThreadRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def create(self, thread_id: UUID, user_id: str) -> Thread:
        async with self._pool.connection() as conn:
            (row,) = await (await conn.execute(_INSERT, (thread_id, user_id))).fetchall()
        return _to_thread(row)

    async def get(self, thread_id: UUID) -> Thread | None:
        async with self._pool.connection() as conn:
            row = await (await conn.execute(_SELECT, (thread_id,))).fetchone()
        return _to_thread(row) if row else None

    async def acquire_lease(
        self, thread_id: UUID, user_id: str, owner: UUID, ttl: timedelta
    ) -> bool:
        async with self._pool.connection() as conn:
            cursor = await conn.execute(_ACQUIRE, (ttl, owner, thread_id, user_id))
            return await cursor.fetchone() is not None

    async def renew_lease(self, thread_id: UUID, owner: UUID, ttl: timedelta) -> bool:
        async with self._pool.connection() as conn:
            cursor = await conn.execute(_RENEW, (ttl, thread_id, owner))
        return cursor.rowcount > 0

    async def release_lease(self, thread_id: UUID, owner: UUID) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(_RELEASE, (thread_id, owner))


# psycopg's dict_row factory types row values as dict[str, Any].
def _to_thread(row: dict[str, Any]) -> Thread:
    return Thread(id=row["id"], user_id=row["user_id"], last_active_at=row["last_active_at"])
