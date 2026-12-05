import asyncio
import json
from collections.abc import Awaitable, Callable

import cohere
import httpx
import pytest
from structlog.testing import capture_logs

from shopassist.retrieval.rerank import RERANK_MODEL, CohereReranker, NoopReranker

DOCUMENTS = ["usb cable", "noise cancelling headphones", "wireless earbuds"]

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


async def _rerank(handler: Handler, timeout_s: float = 1.0, top_n: int = 2) -> list[int]:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = cohere.AsyncClientV2(api_key="test", httpx_client=http_client, max_retries=0)
    return await CohereReranker(client, timeout_s).rerank("headphones", DOCUMENTS, top_n)


async def test_cohere_reranker_returns_the_ranked_indices() -> None:
    requests: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        results = [{"index": 1, "relevance_score": 0.9}, {"index": 2, "relevance_score": 0.4}]
        return httpx.Response(200, json={"id": "r1", "results": results})

    assert await _rerank(handler) == [1, 2]
    assert requests == [
        {"model": RERANK_MODEL, "query": "headphones", "documents": DOCUMENTS, "top_n": 2}
    ]


async def _slow(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(1)
    return httpx.Response(200, json={"id": "r1", "results": []})


async def _server_error(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"message": "unavailable"})


async def _unreachable(request: httpx.Request) -> httpx.Response:
    msg = "connection refused"
    raise httpx.ConnectError(msg, request=request)


@pytest.mark.parametrize(
    ("handler", "error"),
    [
        (_slow, "TimeoutError"),
        (_server_error, "InternalServerError"),
        (_unreachable, "ConnectError"),
    ],
)
async def test_cohere_reranker_keeps_the_given_order_when_cohere_fails(
    handler: Handler, error: str
) -> None:
    with capture_logs() as logs:
        ranking = await _rerank(handler, timeout_s=0.05)

    assert ranking == [0, 1]
    assert logs == [{"event": "rerank.degraded", "error": error, "log_level": "warning"}]


async def test_cohere_reranker_skips_the_request_without_documents() -> None:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_unreachable))
    client = cohere.AsyncClientV2(api_key="test", httpx_client=http_client)

    assert await CohereReranker(client, timeout_s=1).rerank("headphones", [], 5) == []


async def test_noop_reranker_keeps_the_order_and_cuts_to_top_n() -> None:
    assert await NoopReranker().rerank("headphones", DOCUMENTS, 2) == [0, 1]
    assert await NoopReranker().rerank("headphones", DOCUMENTS, 10) == [0, 1, 2]
