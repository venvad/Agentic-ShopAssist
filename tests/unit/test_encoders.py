import asyncio
import json
import math
from collections.abc import Sequence

import httpx
from openai import AsyncOpenAI

from shopassist.retrieval.embedder import (
    EMBEDDING_DIM,
    CachedEmbedder,
    FakeEmbedder,
    OpenAIEmbedder,
    hashed_vector,
    tokenize,
)
from shopassist.retrieval.sparse import FakeSparseEncoder


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_tokenize_splits_model_numbers_on_punctuation() -> None:
    assert tokenize("Sony WH-1000XM5, black!") == ["sony", "wh", "1000xm5", "black"]


async def test_fake_embedder_is_deterministic_and_normalized() -> None:
    first, second = await FakeEmbedder().embed(
        ["Noise cancelling headphones", "noise CANCELLING headphones"]
    )

    assert len(first) == EMBEDDING_DIM
    assert first == second
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0)


async def test_fake_embedder_scores_shared_words_higher() -> None:
    query, related, unrelated = await FakeEmbedder().embed(
        ["wireless headphones", "bluetooth wireless headphones", "usb c charger"]
    )

    assert _cosine(query, related) > _cosine(query, unrelated)


async def test_fake_embedder_returns_a_zero_vector_for_text_without_tokens() -> None:
    [vector] = await FakeEmbedder().embed(["--"])

    assert not any(vector)


async def test_fake_sparse_encoder_counts_terms() -> None:
    [vector] = await FakeSparseEncoder().encode_documents(["AX-210 ax 210 charger"])

    assert sorted(vector.values) == [1.0, 2.0, 2.0]
    assert list(vector.indices) == sorted(vector.indices)


async def test_openai_embedder_sends_the_model_and_keeps_input_order() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        # The API may return items out of order; `index` says where each belongs.
        data = [
            {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
            {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
        ]
        usage = {"prompt_tokens": 2, "total_tokens": 2}
        return httpx.Response(
            200, json={"object": "list", "data": data, "model": "m", "usage": usage}
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with AsyncOpenAI(api_key="test", http_client=http_client, max_retries=0) as client:
        vectors = await OpenAIEmbedder(client).embed(["first", "second"])

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert requests[0]["model"] == "text-embedding-3-small"
    assert requests[0]["input"] == ["first", "second"]


async def test_openai_embedder_skips_the_request_for_empty_input() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with AsyncOpenAI(api_key="test", http_client=http_client, max_retries=0) as client:
        assert await OpenAIEmbedder(client).embed([]) == []
    assert requests == []


class _CountingEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(text))] for text in texts]


async def test_cached_embedder_embeds_each_normalized_query_once() -> None:
    inner = _CountingEmbedder()
    cached = CachedEmbedder(inner)

    first = await cached.embed(["Sony  Headphones", "usb cable"])
    second = await cached.embed(["sony headphones", "usb cable", "New query"])

    assert inner.calls == [["sony headphones", "usb cable"], ["new query"]]
    assert first == [[15.0], [9.0]]
    assert second == [[15.0], [9.0], [9.0]]


async def test_cached_embedder_evicts_the_least_recently_used_query() -> None:
    inner = _CountingEmbedder()
    cached = CachedEmbedder(inner, max_entries=2)
    await cached.embed(["a", "b"])
    await cached.embed(["a"])  # "b" is now the least recently used

    await cached.embed(["c"])
    await cached.embed(["a", "b"])

    assert inner.calls == [["a", "b"], ["c"], ["b"]]


async def test_cached_embedder_handles_eviction_across_concurrent_await() -> None:
    entered = asyncio.Event()
    proceed = asyncio.Event()

    class _PausingEmbedder:
        async def embed(self, texts: Sequence[str]) -> list[list[float]]:
            if "miss" in texts:
                entered.set()
                await proceed.wait()
            return [[float(len(t))] for t in texts]

    cached = CachedEmbedder(_PausingEmbedder(), max_entries=2)
    await cached.embed(["hit", "old"])

    task = asyncio.create_task(cached.embed(["hit", "miss"]))
    await entered.wait()
    # Evict both "hit" and "old" while `task` is suspended inside _embedder.embed(["miss"]).
    await cached.embed(["x", "y"])
    proceed.set()

    assert await task == [[3.0], [4.0]]


async def test_fake_embedder_returns_scripted_vectors_for_exact_texts() -> None:
    scripted = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    embedder = FakeEmbedder(scripted={"quiet flights": scripted})

    exact, other = await embedder.embed(["quiet flights", "Quiet flights"])

    assert exact == scripted
    assert other == hashed_vector("Quiet flights")


async def test_fake_sparse_encoder_encodes_queries_like_documents() -> None:
    encoder = FakeSparseEncoder()

    [document] = await encoder.encode_documents(["AX-210 headphones"])

    assert await encoder.encode_query("AX-210 headphones") == document
