"""Evaluation command line: a composition root, like the `shopassist` CLI.

python -m evals.cli run [--suite smoke|full] [--suite-filter NAME ...] [--collection-version N]
python -m evals.cli generate-seed [--kind retrieval|generation] [--rows N]
python -m evals.cli calibrate-judge [--sample N]

`run` writes `evals/out/summary.md` and exits 1 for skipped suites or missing or failing
scores required by `evals/thresholds.yaml`. Setting `LANGSMITH_API_KEY` also uploads model suites
as LangSmith experiments. `run --suite-filter turns` measures cost and latency by turn type.
`calibrate-judge --sample N` copies N of the last generation run's judge verdicts to
`evals/out/judge_labels.jsonl` for a person to label (and the verdicts to `judge_key.jsonl`,
which later runs leave alone); `calibrate-judge` then compares them.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client
from pydantic import SecretStr

from evals.calibration import JUDGE_VERDICTS, CalibrationInputError, calibrate_judge
from evals.datasets import DATASET_FILES, SEED_ROWS, SMOKE_ROWS, SUITES, generate_seed, load_rows
from evals.evaluators import generation, routing, tool_calls, trajectories, turns
from evals.evaluators.retrieval import (
    TOP_K,
    RetrievalRow,
    SearchFn,
    TimedReranker,
    dense_search,
    evaluate,
    format_table,
    latency_summary,
)
from evals.experiments import Experiment, run_rows
from evals.judge import create_judge
from evals.summary import SuiteResult, load_minimums, summarize
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import ParentGraph, build_graph, checkpoint_serializer, prompt_versions
from shopassist.agents.specs import SPECS
from shopassist.agents.worker import build_worker
from shopassist.api.deps import AppDeps
from shopassist.config import MissingAPIKeyError, Settings
from shopassist.infra import db, qdrant
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.llm.gateway import ChatModels, create_gateway, prepare_litellm_import
from shopassist.main import build_dependencies, search_providers
from shopassist.observability.logging import configure_logging
from shopassist.retrieval.hybrid import QdrantHybridRetriever
from shopassist.retrieval.rerank import RERANK_MODEL, NoopReranker
from shopassist.services.catalog_service import CatalogService

EVALS = Path(__file__).parent
THRESHOLDS = EVALS / "thresholds.yaml"
SUMMARY = EVALS / "out" / "summary.md"
SEARCH_QUERIES = EVALS / "out" / "search_queries.jsonl"  # the trajectories' searches


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = Settings()
    configure_logging(settings.log.level, settings.app_version)
    try:
        if args.command == "run":
            return asyncio.run(run(settings, args))
        if args.command == "calibrate-judge":
            output = calibrate_judge(args.sample)
        else:
            output = asyncio.run(generate_seed(settings, args.kind, args.rows))
    except (MissingAPIKeyError, CalibrationInputError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(output + "\n")
    return 0


async def run(settings: Settings, args: argparse.Namespace) -> int:
    """Return a nonzero exit code for failures and incomplete runs."""
    names = args.suite_filter or SUITES
    results = [await _run_suite(settings, name, args) for name in names]
    summary, complete = summarize(args.suite, results, load_minimums(THRESHOLDS))
    SUMMARY.parent.mkdir(exist_ok=True)
    SUMMARY.write_text(summary, encoding="utf-8")
    sys.stdout.write(summary)
    return 0 if complete else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="run the eval suites and check their gates")
    run_cmd.add_argument(
        "--suite", choices=["smoke", "full"], default="full", help="smoke = the first rows only"
    )
    run_cmd.add_argument(
        "--suite-filter",
        action="append",
        choices=list(DATASET_FILES),
        help="run only this suite (repeat for several)",
    )
    run_cmd.add_argument(
        "--collection-version",
        type=_parse_positive_int,
        help="search products_vN/reviews_vN instead of the aliases",
    )

    seed_cmd = commands.add_parser("generate-seed", help="draft a dataset from the catalog")
    seed_cmd.add_argument("--kind", choices=list(SEED_ROWS), default="retrieval")
    seed_cmd.add_argument("--rows", type=_parse_positive_int, help="default: 150 or 100")

    calibrate_cmd = commands.add_parser(
        "calibrate-judge", help="compare the judge's verdicts with a person's labels"
    )
    calibrate_cmd.add_argument(
        "--sample",
        type=_parse_positive_int,
        help="write N unlabeled verdicts to label instead of comparing",
    )
    return parser


def _parse_positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        msg = "must be 1 or more"
        raise argparse.ArgumentTypeError(msg)
    return number


async def _run_suite(settings: Settings, name: str, args: argparse.Namespace) -> SuiteResult:  # noqa: PLR0911 - one return per suite
    limit = SMOKE_ROWS[name] if args.suite == "smoke" else None
    path = DATASET_FILES[name]
    if name.startswith("retrieval"):
        rows = load_rows(RetrievalRow, path, limit)
        modes, report = await run_retrieval(
            settings, rows, args.collection_version, needs=name == "retrieval_needs"
        )
        metrics = {
            f"{name}.{mode}.{k}": v for mode, values in modes.items() for k, v in values.items()
        }
        return SuiteResult(name, metrics, f"{len(rows)} queries\n\n{report}")
    if settings.llm.fake:
        return SuiteResult(
            name, {}, "skipped: it evaluates real models (LLM__FAKE=true)", skipped=True
        )
    experiment = _experiment(settings, name, args.suite, args.collection_version)
    if name == "routing":
        return await run_routing(
            settings, name, load_rows(routing.RoutingRow, path, limit), experiment
        )
    if name == "tool_calls":
        return await run_tool_calls(
            settings, name, load_rows(tool_calls.ToolCallRow, path, limit), experiment
        )
    if name == "turns":
        return await run_turns(settings, load_rows(turns.TurnRow, path, limit), experiment)
    if name == "trajectories":
        return await run_trajectories(
            settings, load_rows(trajectories.ScenarioRow, path, limit), experiment
        )
    return await run_generation(
        settings, load_rows(generation.GenerationRow, path, limit), experiment
    )


def _app_models(router_config: str) -> dict[str, str]:
    """Configured deployment models from `router.yaml`, for experiment traceability."""
    router = yaml.safe_load(Path(router_config).read_text(encoding="utf-8"))
    return {d["model_name"]: d["litellm_params"]["model"] for d in router["model_list"]}


def _experiment(
    settings: Settings, suite: str, size: str, collection_version: int | None = None
) -> Experiment | None:
    key = _secret_value(settings.langsmith_api_key)
    if not key:
        return None
    metadata: dict[str, object] = {
        "prompt_versions": prompt_versions(),
        "app_models": _app_models(settings.llm.router_config),
        "version": settings.app_version,
        "judge_model": settings.evals.judge_model,
    }
    if collection_version is not None:
        metadata["collection_version"] = collection_version
    return Experiment(Client(api_key=key), suite, size, metadata)


async def run_routing(
    settings: Settings,
    name: str,
    rows: Sequence[routing.RoutingRow],
    experiment: Experiment | None,
) -> SuiteResult:
    """Score the coordinator's first decision with the production graph and model router; the
    judge grades the replies to adversarial rows.
    """
    graph = build_graph(_gateway(settings), settings.agent, checkpointer=None)
    run_row = partial(routing.run_row, graph, create_judge(settings).declines)
    results, experiment_name = await run_rows(rows, run_row, routing.scores, experiment)
    return _suite_result(
        name,
        routing.metrics(results),
        routing.format_report(results),
        experiment_name,
        len(rows),
        routing.metric_rows(results),
    )


async def run_tool_calls(
    settings: Settings,
    name: str,
    rows: Sequence[tool_calls.ToolCallRow],
    experiment: Experiment | None,
) -> SuiteResult:
    """Score each agent's first tool choice with the production worker and model router."""
    model = _gateway(settings)["agent-default"]
    workers = {agent: build_worker(SPECS[agent], model) for agent in {row.agent for row in rows}}
    run_row = partial(tool_calls.run_row, workers)
    results, experiment_name = await run_rows(rows, run_row, tool_calls.scores, experiment)
    report = tool_calls.format_report(results)
    return _suite_result(
        name,
        tool_calls.metrics(results),
        report,
        experiment_name,
        len(rows),
        tool_calls.metric_rows(results),
    )


@asynccontextmanager
async def _evaluation(
    settings: Settings,
) -> AsyncIterator[tuple[ParentGraph, AppDeps, db.Pool, TimedReranker]]:
    async with (
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as client,
        search_providers(settings) as (embedder, sparse, reranker),
    ):
        timed = TimedReranker(reranker)
        graph = build_graph(
            _gateway(settings), settings.agent, InMemorySaver(serde=checkpoint_serializer())
        )
        deps = build_dependencies(settings, pool, client, (embedder, sparse, timed), graph)
        yield graph, deps, pool, timed


@asynccontextmanager
async def _shopper(pool: db.Pool, deps: AppDeps) -> AsyncIterator[RequestContext]:
    """Remove only this attempt's writes, including after a model or judge failure."""
    user = f"eval:{uuid4()}"
    try:
        yield deps.request_context(user, uuid4())
    finally:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM inventory.reservations WHERE user_id = %s", (user,))
            await conn.execute("DELETE FROM commerce.carts WHERE user_id = %s", (user,))


async def run_generation(
    settings: Settings, rows: Sequence[generation.GenerationRow], experiment: Experiment | None
) -> SuiteResult:
    judge = create_judge(settings)
    async with _evaluation(settings) as (graph, deps, pool, _):

        async def run_row(row: generation.GenerationRow) -> generation.RowResult:
            async with _shopper(pool, deps) as context:
                return await generation.run_row(
                    graph, context, judge.claims, judge.meets_rubric, row
                )

        results, experiment_name = await run_rows(rows, run_row, generation.scores, experiment)
    records = generation.verdict_records(results)
    JUDGE_VERDICTS.parent.mkdir(exist_ok=True)
    JUDGE_VERDICTS.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    report = generation.format_report(results)
    return _suite_result(
        "generation",
        generation.metrics(results),
        report,
        experiment_name,
        len(rows),
        generation.metric_rows(results),
    )


async def run_turns(
    settings: Settings, rows: Sequence[turns.TurnRow], experiment: Experiment | None
) -> SuiteResult:
    """Run rows serially so the timing and reranker counters cover one shopper."""
    price = _rerank_usd_per_call()
    async with _evaluation(settings) as (graph, deps, pool, timed):

        async def run_row(row: turns.TurnRow) -> turns.TurnCost:
            async with _shopper(pool, deps) as context:
                return await turns.run_row(graph, context, timed, price, row)

        results, experiment_name = await run_rows(
            rows, run_row, turns.scores, experiment, max_concurrency=1
        )
    report = turns.format_report(results, timed.latencies_ms)
    return _suite_result("turns", turns.metrics(results), report, experiment_name, len(rows))


async def run_trajectories(
    settings: Settings, rows: Sequence[trajectories.ScenarioRow], experiment: Experiment | None
) -> SuiteResult:
    """Grade full conversations through the graph, including actual cart and stock writes."""
    judge = create_judge(settings)
    async with _evaluation(settings) as (graph, deps, pool, _):

        async def read_state(user_id: str) -> trajectories.FinalState:
            cart = await deps.carts.get(user_id)
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_ACTIVE_RESERVATIONS, (user_id,))
                held = {row["asin"]: int(row["quantity"]) for row in await cur.fetchall()}
            return trajectories.FinalState({i.asin: i.quantity for i in cart.items}, held)

        run_row = partial(
            trajectories.run_row,
            graph,
            partial(_shopper, pool, deps),
            read_state,
            judge.meets_rubric,
        )
        # Run serially: scenarios share 14 catalog products and active holds reduce stock seen
        # by concurrent scenarios.
        results, experiment_name = await run_rows(
            rows, run_row, trajectories.scores, experiment, max_concurrency=1
        )
    records = trajectories.search_query_records(results)
    SEARCH_QUERIES.parent.mkdir(exist_ok=True)
    SEARCH_QUERIES.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return _suite_result(
        "trajectories",
        trajectories.metrics(results),
        trajectories.format_report(results),
        experiment_name,
        len(rows),
        trajectories.metric_rows(results),
    )


# A shopper's live holds, per product, summed over warehouses.
_ACTIVE_RESERVATIONS = """
SELECT asin, SUM(quantity) AS quantity FROM inventory.reservations
WHERE user_id = %s AND status = 'active' AND expires_at > now() GROUP BY asin
"""


def _rerank_usd_per_call() -> float:
    """Cohere's price for one rerank call, from LiteLLM's price list (the app calls Cohere
    directly, so no response carries it).
    """
    prepare_litellm_import()
    import litellm

    return float(litellm.model_cost[RERANK_MODEL]["input_cost_per_query"])


def _gateway(settings: Settings) -> ChatModels:
    # Eval calls aren't production traffic, and their metric lines would bury the summary.
    return create_gateway(settings, metrics=False)


def _suite_result(
    name: str,
    metrics: dict[str, float],
    report: str,
    experiment: str | None,
    rows: int,
    metric_rows: dict[str, int] | None = None,
) -> SuiteResult:
    prefixed = {f"{name}.{metric}": value for metric, value in metrics.items()}
    prefixed_rows = {f"{name}.{metric}": n for metric, n in (metric_rows or {}).items()}
    return SuiteResult(name, prefixed, f"{rows} rows\n\n{report}", experiment, prefixed_rows)


async def run_retrieval(
    settings: Settings,
    rows: Sequence[RetrievalRow],
    collection_version: int | None,
    *,
    needs: bool = False,
) -> tuple[dict[str, dict[str, float]], str]:
    """Score `dense`, `hybrid` and `hybrid_rerank`, and report the reranker's latency."""
    products = settings.qdrant.products_alias
    reviews = settings.qdrant.reviews_alias
    if collection_version is not None:
        products = qdrant.versioned_collection(products, collection_version)
        reviews = qdrant.versioned_collection(reviews, collection_version)
    async with (
        search_providers(settings) as (embedder, sparse, reranker),
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as client,
    ):
        retriever = QdrantHybridRetriever(
            client, embedder, sparse, products, reviews, settings.retrieval.candidates
        )
        catalog = CatalogRepository(pool)
        timed = TimedReranker(reranker)
        modes: dict[str, SearchFn] = {
            "dense": partial(dense_search, client, embedder, products),
            "hybrid": _product_search(CatalogService(retriever, catalog, NoopReranker())),
            "hybrid_rerank": _product_search(CatalogService(retriever, catalog, timed)),
        }
        results = {
            mode: await evaluate(rows, search, needs=needs) for mode, search in modes.items()
        }
    if len(timed.latencies_ms) > 1:
        summary = {k: round(v) for k, v in latency_summary(timed.latencies_ms).items()}
        latency_line = f"rerank latency ms: {json.dumps(summary)}"
    else:
        latency_line = f"rerank latency ms: too few calls ({len(timed.latencies_ms)})"
    report = f"collection: {products}\n\n{format_table(results)}\n\n{latency_line}"
    return results, report


def _product_search(service: CatalogService) -> SearchFn:
    async def search(query: str) -> list[str]:
        return [p.asin for p in await service.search_products(query, top_k=TOP_K)]

    return search


def _secret_value(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret else None


if __name__ == "__main__":
    sys.exit(main())
