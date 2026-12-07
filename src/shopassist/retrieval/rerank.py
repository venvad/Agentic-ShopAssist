"""Reranking fused search candidates: Cohere in production, a pass-through offline."""

import asyncio
from collections.abc import Sequence

import cohere
import httpx
import structlog

log = structlog.get_logger()

RERANK_MODEL = "rerank-v4.0-fast"  # same quality as pro on our eval, 20% cheaper (docs/perf.md)


class CohereReranker:
    """Reranks with Cohere, keeping the given order if Cohere is slow or failing.

    Search must still answer during a Cohere outage, so a timeout or error degrades the
    ranking to the fused (RRF) order and logs `rerank.degraded` instead of failing the request.
    """

    def __init__(self, client: cohere.AsyncClientV2, timeout_s: float) -> None:
        self._client = client
        self._timeout_s = timeout_s

    async def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[int]:
        if not documents:  # the API rejects an empty document list
            return []
        try:
            async with asyncio.timeout(self._timeout_s):
                response = await self._client.rerank(
                    model=RERANK_MODEL, query=query, documents=list(documents), top_n=top_k
                )
        except (TimeoutError, cohere.core.ApiError, httpx.HTTPError) as exc:
            log.warning("rerank.degraded", error=type(exc).__name__)
            return list(range(min(top_k, len(documents))))
        return [result.index for result in response.results]


class NoopReranker:
    """Keeps the fused order; used offline (`LLM__FAKE=true`)."""

    async def rerank(self, query: str, documents: Sequence[str], top_k: int) -> list[int]:
        return list(range(min(top_k, len(documents))))
