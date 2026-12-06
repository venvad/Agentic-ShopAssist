"""Evaluation command line (spec §13): a composition root, like the `shopassist` CLI.

python -m evals.cli run [--suite smoke|full] [--suite-filter NAME] [--collection-version N]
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
from pydantic import SecretStr

from evals.evaluators import routing, tool_calls
from evals.evaluators.retrieval import (
    TOP_K,
    RetrievalRow,
    SearchFn,
    TimedReranker,
    dense_search,
    evaluate,
    format_table,
    latency_summary,
    load_rows,
)
from evals.seed import draft_retrieval_rows
from shopassist.agents.graph import build_graph
from shopassist.agents.specs import SPECS
from shopassist.agents.worker import build_worker
from shopassist.config import MissingAPIKeyError, Settings
from shopassist.domain.ports import Embedder, Reranker, SparseEncoder
from shopassist.infra import db, qdrant
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.llm.gateway import create_gateway
from shopassist.observability.logging import configure_logging
from shopassist.retrieval.embedder import CachedEmbedder, FakeEmbedder, OpenAIEmbedder
from shopassist.retrieval.hybrid import QdrantHybridRetriever
from shopassist.retrieval.rerank import CohereReranker, NoopReranker
from shopassist.retrieval.sparse import BM25Encoder, FakeSparseEncoder
from shopassist.services.catalog_service import CatalogService

DATASETS = Path(__file__).parent / "datasets"
RETRIEVAL_DATASET = DATASETS / "retrieval.jsonl"
TOOL_CALLS_DATASET = DATASETS / "tool_calls.jsonl"
ROUTING_DATASET = DATASETS / "routing.jsonl"
SUITES = ("retrieval", "routing", "tool_calls")
# Frozen held-out sets for the routing and tool_calls suites. They run only when named with
# --suite-filter, so a default run never scores them (docs/decisions.md, held-out evals).
HOLDOUT_SUITES = {
    "routing_holdout": DATASETS / "routing_holdout.jsonl",
    "tool_calls_holdout": DATASETS / "tool_calls_holdout.jsonl",
}
# The smoke suite runs the first N rows of each dataset.
SMOKE_ROWS = {
    "retrieval": 50,
    "routing": 60,
    "tool_calls": 60,
    "routing_holdout": 60,
    "tool_calls_holdout": 45,
}
SEED_ROWS = 150
OPENAI_RETRIES = 3


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(settings.log.level, settings.app_version)
    try:
        output = asyncio.run(_run(args, settings))
    except MissingAPIKeyError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(output + "\n")
    return 0


async def _run(args: argparse.Namespace, settings: Settings) -> str:
    if args.command == "run":
        suites = [args.suite_filter] if args.suite_filter else SUITES
        reports = [await _run_suite(settings, name, args) for name in suites]
        return "\n\n".join(reports)
    drafted = await generate_seed(settings, args.rows)
    RETRIEVAL_DATASET.write_text(
        "".join(row.model_dump_json() + "\n" for row in drafted), encoding="utf-8"
    )
    return json.dumps({"rows": len(drafted), "path": str(RETRIEVAL_DATASET)})


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="run the eval suites and print their tables")
    run_cmd.add_argument(
        "--suite", choices=["smoke", "full"], default="full", help="smoke = the first rows only"
    )
    run_cmd.add_argument(
        "--suite-filter", choices=[*SUITES, *HOLDOUT_SUITES], help="run only this suite"
    )
    run_cmd.add_argument(
        "--collection-version",
        type=_parse_positive_int,
        help="search products_vN/reviews_vN instead of the aliases",
    )

    seed_cmd = commands.add_parser("generate-seed", help="draft retrieval.jsonl from the catalog")
    seed_cmd.add_argument("--rows", type=_parse_positive_int, default=SEED_ROWS)
    return parser


def _parse_positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        msg = "must be 1 or more"
        raise argparse.ArgumentTypeError(msg)
    return number


async def _run_suite(settings: Settings, name: str, args: argparse.Namespace) -> str:
    limit = SMOKE_ROWS[name] if args.suite == "smoke" else None
    if name == "retrieval":
        queries = load_rows(RETRIEVAL_DATASET, limit)
        report = await run_retrieval(settings, queries, args.collection_version)
        return f"retrieval ({args.suite}, {len(queries)} queries)\n\n{report}"
    if settings.llm.fake:
        return f"{name}: skipped (it evaluates real models; LLM__FAKE=true)"
    if name in ("routing", "routing_holdout"):
        conversations = routing.load_rows(HOLDOUT_SUITES.get(name, ROUTING_DATASET), limit)
        report = await run_routing(settings, conversations)
        return f"{name} ({args.suite}, {len(conversations)} conversations)\n\n{report}"
    tasks = tool_calls.load_rows(HOLDOUT_SUITES.get(name, TOOL_CALLS_DATASET), limit)
    report = await run_tool_calls(settings, tasks)
    return f"{name} ({args.suite}, {len(tasks)} tasks)\n\n{report}"


async def run_routing(settings: Settings, rows: Sequence[routing.RoutingRow]) -> str:
    """Score the coordinator's first decision with the production graph and model router."""
    graph = build_graph(create_gateway(settings), settings.agent, checkpointer=None)
    return routing.format_report(await routing.evaluate(rows, graph))


async def run_tool_calls(settings: Settings, rows: Sequence[tool_calls.ToolCallRow]) -> str:
    """Score each agent's first tool choice with the production worker and model router."""
    gateway = create_gateway(settings)
    workers = {name: build_worker(SPECS[name], gateway) for name in {row.agent for row in rows}}
    return tool_calls.format_report(await tool_calls.evaluate(rows, workers))


async def run_retrieval(
    settings: Settings, rows: Sequence[RetrievalRow], collection_version: int | None
) -> str:
    """Score `dense`, `hybrid` and `hybrid_rerank`, and report the reranker's latency."""
    products = settings.qdrant.products_alias
    reviews = settings.qdrant.reviews_alias
    if collection_version is not None:
        products = qdrant.versioned_collection(products, collection_version)
        reviews = qdrant.versioned_collection(reviews, collection_version)
    async with (
        _search_providers(settings) as (embedder, sparse, reranker),
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as client,
    ):
        cached = CachedEmbedder(embedder)
        retriever = QdrantHybridRetriever(
            client, cached, sparse, products, reviews, settings.retrieval.candidates
        )
        catalog = CatalogRepository(pool)
        timed = TimedReranker(reranker)
        modes: dict[str, SearchFn] = {
            "dense": partial(dense_search, client, cached, products),
            "hybrid": _product_search(CatalogService(retriever, catalog, NoopReranker())),
            "hybrid_rerank": _product_search(CatalogService(retriever, catalog, timed)),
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
    api_key = _secret_value(settings.openai_api_key)
    if not api_key:
        msg = "generate-seed calls the real seed model: set OPENAI_API_KEY"
        raise MissingAPIKeyError(msg)
    async with (
        AsyncOpenAI(api_key=api_key, max_retries=OPENAI_RETRIES) as client,
        db.create_pool(settings.db) as pool,
    ):
        return await draft_retrieval_rows(
            CatalogRepository(pool), client, settings.evals.seed_model, rows
        )


def _product_search(service: CatalogService) -> SearchFn:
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
    async with (
        AsyncOpenAI(
            api_key=_secret_value(settings.openai_api_key), max_retries=OPENAI_RETRIES
        ) as openai_client,
        cohere.AsyncClientV2(api_key=_secret_value(settings.cohere_api_key)) as cohere_client,
    ):
        timeout_s = settings.retrieval.rerank_timeout_ms / 1000
        yield (
            OpenAIEmbedder(openai_client),
            await BM25Encoder.load(),
            CohereReranker(cohere_client, timeout_s),
        )


def _secret_value(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret else None


if __name__ == "__main__":
    sys.exit(main())
