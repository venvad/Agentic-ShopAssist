"""Evaluation command line (spec §13): a composition root, like the `shopassist` CLI.

python -m evals.cli run [--suite smoke|full] [--collection-version N]
python -m evals.cli generate-seed [--rows N]
"""

import argparse
import asyncio
import json
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import cohere
from openai import AsyncOpenAI

from evals.evaluators.retrieval import (
    TOP_K,
    RetrievalRow,
    Search,
    TimedReranker,
    dense_search,
    evaluate,
    format_table,
    latency_summary,
    load_rows,
)
from evals.seed import draft_retrieval_rows
from shopassist.config import MissingApiKeyError, Settings
from shopassist.domain.ports import Embedder, Reranker, SparseEncoder
from shopassist.infra import db, qdrant
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.observability.logging import configure_logging
from shopassist.retrieval.embedder import CachedEmbedder, FakeEmbedder, OpenAIEmbedder
from shopassist.retrieval.hybrid import QdrantHybridRetriever
from shopassist.retrieval.rerank import CohereReranker, NoopReranker
from shopassist.retrieval.sparse import BM25Encoder, FakeSparseEncoder
from shopassist.services.catalog_service import CatalogService

RETRIEVAL_DATASET = Path(__file__).parent / "datasets" / "retrieval.jsonl"
SMOKE_ROWS = 50
SEED_ROWS = 150
OPENAI_RETRIES = 3


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = Settings()
    configure_logging(settings.log.level, settings.app_version)
    try:
        if args.command == "run":
            rows = load_rows(RETRIEVAL_DATASET, SMOKE_ROWS if args.suite == "smoke" else None)
            report = asyncio.run(run_retrieval(settings, rows, args.collection_version))
            output = f"retrieval ({args.suite}, {len(rows)} queries)\n\n{report}"
        else:
            drafted = asyncio.run(generate_seed(settings, args.rows))
            RETRIEVAL_DATASET.write_text(
                "".join(row.model_dump_json() + "\n" for row in drafted), encoding="utf-8"
            )
            output = json.dumps({"rows": len(drafted), "path": str(RETRIEVAL_DATASET)})
    except MissingApiKeyError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(output + "\n")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="run the retrieval eval and print its table")
    run_cmd.add_argument(
        "--suite", choices=["smoke", "full"], default="full", help=f"smoke = first {SMOKE_ROWS}"
    )
    run_cmd.add_argument(
        "--collection-version",
        type=_positive_int,
        help="search products_vN/reviews_vN instead of the aliases",
    )

    seed_cmd = commands.add_parser("generate-seed", help="draft retrieval.jsonl from the catalog")
    seed_cmd.add_argument("--rows", type=_positive_int, default=SEED_ROWS)
    return parser


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        msg = "must be 1 or more"
        raise argparse.ArgumentTypeError(msg)
    return number


async def run_retrieval(
    settings: Settings, rows: Sequence[RetrievalRow], collection_version: int | None
) -> str:
    """Score `dense`, `hybrid` and `hybrid_rerank`, and report the reranker's latency."""
    aliases = (settings.qdrant.products_alias, settings.qdrant.reviews_alias)
    products, reviews = (
        tuple(qdrant.versioned_collection(alias, collection_version) for alias in aliases)
        if collection_version is not None
        else aliases
    )
    async with (
        _search_providers(settings) as (embedder, sparse, reranker),
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as client,
    ):
        cached = CachedEmbedder(embedder)
        retriever = QdrantHybridRetriever(
            client, cached, sparse, (products, reviews), settings.retrieval.candidates
        )
        catalog = CatalogRepository(pool)
        timed = TimedReranker(reranker)
        modes: dict[str, Search] = {
            "dense": partial(dense_search, client, cached, products),
            "hybrid": _product_search(
                CatalogService(retriever, catalog, NoopReranker(), rerank_reviews=False)
            ),
            "hybrid_rerank": _product_search(
                CatalogService(retriever, catalog, timed, rerank_reviews=False)
            ),
        }
        results = {mode: await evaluate(rows, search) for mode, search in modes.items()}
    latency = latency_summary(timed.latencies_ms)
    return (
        f"collection: {products}\n\n{format_table(results)}\n\n"
        f"rerank latency ms: {json.dumps({k: round(v) for k, v in latency.items()})}"
    )


async def generate_seed(settings: Settings, rows: int) -> list[RetrievalRow]:
    # There's no offline seed model, so `LLM__FAKE=true` doesn't waive the key. Without one,
    # the SDK would read OPENAI_API_KEY from the environment itself, bypassing `Settings`.
    api_key = _openai_key(settings)
    if not api_key:
        msg = "generate-seed calls the real seed model: set OPENAI_API_KEY"
        raise MissingApiKeyError(msg)
    async with (
        AsyncOpenAI(api_key=api_key, max_retries=OPENAI_RETRIES) as client,
        db.create_pool(settings.db) as pool,
    ):
        return await draft_retrieval_rows(
            CatalogRepository(pool), client, settings.evals.seed_model, rows
        )


def _product_search(service: CatalogService) -> Search:
    async def search(query: str) -> list[str]:
        return [p.asin for p in await service.search_products(query, top_k=TOP_K)]

    return search


@asynccontextmanager
async def _search_providers(
    settings: Settings,
) -> AsyncIterator[tuple[Embedder, SparseEncoder, Reranker]]:
    if settings.llm.fake:
        yield FakeEmbedder(), FakeSparseEncoder(), NoopReranker()
        return
    settings.require_api_keys("OPENAI_API_KEY", "COHERE_API_KEY")
    cohere_key = settings.cohere_api_key.get_secret_value() if settings.cohere_api_key else None
    async with (
        AsyncOpenAI(api_key=_openai_key(settings), max_retries=OPENAI_RETRIES) as openai_client,
        cohere.AsyncClientV2(api_key=cohere_key) as cohere_client,
    ):
        timeout_s = settings.retrieval.rerank_timeout_ms / 1000
        yield (
            OpenAIEmbedder(openai_client),
            await BM25Encoder.load(),
            CohereReranker(cohere_client, timeout_s),
        )


def _openai_key(settings: Settings) -> str | None:
    return settings.openai_api_key.get_secret_value() if settings.openai_api_key else None


if __name__ == "__main__":
    sys.exit(main())
