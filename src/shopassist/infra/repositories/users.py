"""`app.users`: demo accounts with Argon2 password hashes."""

from shopassist.infra.db import Pool

_SELECT_HASH = "SELECT password_hash FROM app.users WHERE username = %s"

_INSERT = """
INSERT INTO app.users (username, password_hash) VALUES (%s, %s)
ON CONFLICT (username) DO NOTHING
"""


class UserRepository:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    async def get_password_hash(self, username: str) -> str | None:
        async with self._pool.connection() as conn:
            row = await (await conn.execute(_SELECT_HASH, (username,))).fetchone()
        return row["password_hash"] if row else None

    async def create(self, username: str, password_hash: str) -> bool:
        async with self._pool.connection() as conn:
            cursor = await conn.execute(_INSERT, (username, password_hash))
        return cursor.rowcount == 1
