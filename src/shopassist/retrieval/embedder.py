"""Dense embeddings: OpenAI in production, a deterministic feature-hashing fake offline."""

import hashlib
import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence

from openai import AsyncOpenAI

from shopassist.domain.ports import Embedder

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
QUERY_CACHE_SIZE = 10_000

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercased alphanumeric runs, so `WH-1000XM5` becomes `wh`, `1000xm5`."""
    return _TOKEN.findall(text.lower())


def token_hash(token: str) -> int:
    """A stable unsigned 32-bit hash; Python's `hash()` is randomized per process."""
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")


def _normalize_query(text: str) -> str:
    """Lowercase and collapse whitespace, so `Sony  Headphones` and `sony headphones` match."""
    return " ".join(text.lower().split())


class OpenAIEmbedder:
    """Embeds with `text-embedding-3-small`; retries are the client's (`max_retries`)."""

    def __init__(self, client: AsyncOpenAI) -> None:
        self._client = client

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:  # the API rejects an empty input list
            return []
        response = await self._client.embeddings.create(model=EMBEDDING_MODEL, input=list(texts))
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class CachedEmbedder:
    """Keeps the vectors of recent search queries in memory (least recently used evicted first).

    The cache key is the normalized query, and the normalized text is also what gets embedded,
    so a vector never depends on which spelling of a query was seen first.
    """

    def __init__(self, embedder: Embedder, max_entries: int = QUERY_CACHE_SIZE) -> None:
        self._embedder = embedder
        self._max_entries = max_entries
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [_normalize_query(text) for text in texts]
        resolved = {key: self._cache[key] for key in keys if key in self._cache}
        missing = list(dict.fromkeys(key for key in keys if key not in resolved))
        if missing:
            vectors = await self._embedder.embed(missing)
            resolved.update(zip(missing, vectors, strict=True))
        for key in keys:
            self._cache[key] = resolved[key]
            self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return [resolved[key] for key in keys]


class FakeEmbedder:
    """Offline embedder: each token adds 1 to a hashed dimension, then the vector is normalized.

    Texts that share words get similar vectors, so offline search returns sensible results.
    `scripted` maps exact texts to fixed vectors, for tests whose query shares no words with
    the document it should find.
    """

    def __init__(self, scripted: Mapping[str, list[float]] | None = None) -> None:
        self._scripted = dict(scripted or {})

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._scripted.get(text) or hashed_vector(text) for text in texts]


def hashed_vector(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    for token in tokenize(text):
        vector[token_hash(token) % EMBEDDING_DIM] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector
