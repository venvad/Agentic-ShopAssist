"""Product retrieval metrics, computed per search mode over a retrieval dataset."""

import math
import statistics
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Annotated

from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient

from shopassist.domain.ports import Embedder, Reranker
from shopassist.retrieval.hybrid import DENSE_VECTOR

TOP_K = 10  # every mode returns this many results; the metrics look at the top 5 and 10
METRICS = ("recall_at_5", "recall_at_10", "precision_at_5", "ndcg_at_5", "mrr", "ndcg_at_10")

SearchFn = Callable[[str], Awaitable[list[str]]]


Grade = Annotated[int, Field(ge=1, le=3)]
"""How well a product answers a query: 1 (somewhat) to 3 (exactly what was asked for)."""


class RetrievalRow(BaseModel):
    query: str = Field(min_length=1)
    # A grade of 0 would count the product as relevant in recall and MRR while adding no gain.
    relevant: dict[str, Grade] = Field(min_length=1)
    # How the query was written (`evals/seed.py` QUERY_STYLES); None in sets from before it was
    # recorded.
    style: str | None = None


def recall_at(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Share of the relevant products found in the top `k`."""
    return len(set(ranked[:k]) & relevant.keys()) / len(relevant)


def precision_at(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Share of the top `k` slots holding a relevant product."""
    return len(set(ranked[:k]) & relevant.keys()) / k


def reciprocal_rank(ranked: Sequence[str], relevant: Mapping[str, int]) -> float:
    """1 / the rank of the first relevant product, or 0 if none was found."""
    return next((1 / rank for rank, asin in enumerate(ranked, start=1) if asin in relevant), 0.0)


def ndcg_at(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Discounted gain of the top `k` (gain = grade), divided by the best possible ordering's."""
    gains = [relevant.get(asin, 0) for asin in ranked[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return _discounted_gain(gains) / _discounted_gain(ideal)


def _discounted_gain(gains: Sequence[int]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def score_query(
    ranked: Sequence[str], relevant: Mapping[str, int], *, needs: bool = False
) -> dict[str, float]:
    # Only the pooled top five were judged for the need-based queries.
    if needs:
        return {
            "precision_at_5": precision_at(ranked, relevant, 5),
            "ndcg_at_5": ndcg_at(ranked, relevant, 5),
        }
    return {
        "recall_at_5": recall_at(ranked, relevant, 5),
        "recall_at_10": recall_at(ranked, relevant, 10),
        "precision_at_5": precision_at(ranked, relevant, 5),
        "ndcg_at_5": ndcg_at(ranked, relevant, 5),
        "mrr": reciprocal_rank(ranked, relevant),
        "ndcg_at_10": ndcg_at(ranked, relevant, 10),
    }


async def dense_search(
    client: AsyncQdrantClient, embedder: Embedder, collection: str, query: str
) -> list[str]:
    """The `dense` baseline: embedding similarity alone, without BM25, fusion or reranking."""
    (vector,) = await embedder.embed([query])
    response = await client.query_points(
        collection, query=vector, using=DENSE_VECTOR, limit=TOP_K, with_payload=["asin"]
    )
    return [(point.payload or {})["asin"] for point in response.points]


async def evaluate(
    rows: Sequence[RetrievalRow], search: SearchFn, *, needs: bool = False
) -> dict[str, float]:
    """Mean of each metric over the rows, searching one query at a time."""
    if not rows:
        msg = "Retrieval requires at least one labeled query"
        raise ValueError(msg)
    scores = [score_query(await search(row.query), row.relevant, needs=needs) for row in rows]
    return {metric: statistics.fmean(s[metric] for s in scores) for metric in scores[0]}


def format_table(results: Mapping[str, Mapping[str, float]]) -> str:
    metrics = list(next(iter(results.values())))
    lines = [
        "| mode | " + " | ".join(metrics) + " |",
        "|---" * (len(metrics) + 1) + "|",
    ]
    lines += [
        f"| {mode} | " + " | ".join(f"{values[m]:.3f}" for m in metrics) + " |"
        for mode, values in results.items()
    ]
    return "\n".join(lines)


class TimedReranker:
    """Records how long each rerank call takes, to calibrate `RETRIEVAL__RERANK_TIMEOUT_MS`.

    One entry per call that reaches the reranker's API, so the count is also the billed calls:
    with no documents, `CohereReranker` returns without calling Cohere.
    """

    def __init__(self, reranker: Reranker) -> None:
        self._reranker = reranker
        self.latencies_ms: list[float] = []

    async def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[int]:
        if not documents:
            return await self._reranker.rerank(query, documents, top_k)
        started = time.perf_counter()
        try:
            return await self._reranker.rerank(query, documents, top_k)
        finally:
            self.latencies_ms.append((time.perf_counter() - started) * 1000)


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """p50, p95 and p99 in milliseconds (needs at least two calls)."""
    percentiles = statistics.quantiles(latencies_ms, n=100, method="inclusive")
    return {
        "calls": len(latencies_ms),
        "p50": percentiles[49],
        "p95": percentiles[94],
        "p99": percentiles[98],
    }
