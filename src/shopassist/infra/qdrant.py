"""The single Qdrant client per process."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from qdrant_client import AsyncQdrantClient

from shopassist.config import QdrantSettings


@asynccontextmanager
async def create_qdrant(settings: QdrantSettings) -> AsyncIterator[AsyncQdrantClient]:
    """Create the shared client for the app's lifetime; no connection is made until first use."""
    client = AsyncQdrantClient(
        url=settings.url,
        api_key=settings.api_key.get_secret_value() or None,
        # Skip the background version probe so init makes no network calls or stderr warnings.
        check_compatibility=False,
    )
    try:
        yield client
    finally:
        await client.close()


async def ping(client: AsyncQdrantClient) -> None:
    """List collections; raises if Qdrant can't be reached."""
    await client.get_collections()
