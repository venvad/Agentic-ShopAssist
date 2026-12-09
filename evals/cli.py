"""Evaluation command line (spec §13): a composition root, like the `shopassist` CLI.

python -m evals.cli run [--suite smoke|full] [--suite-filter NAME ...] [--collection-version N]
python -m evals.cli generate-seed [--kind retrieval|generation] [--rows N]
python -m evals.cli calibrate-judge [--sample N]

`run` writes `evals/out/summary.md` and exits 1 when a metric is below its minimum in
`evals/thresholds.yaml`. With `LANGSMITH_API_KEY` set, the model suites are also uploaded as
LangSmith experiments. `run --suite-filter turns` measures cost and latency per kind of turn.
`calibrate-judge --sample N` copies N of the last generation run's judge verdicts to
`evals/out/judge_labels.jsonl` for a person to label (and the verdicts to `judge_key.jsonl`,
which later runs leave alone); `calibrate-judge` then compares them.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client
from openai import AsyncOpenAI
from pydantic import BaseModel, SecretStr

from evals import calibration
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
    load_rows,
)
from evals.experiments import Experiment, run_rows
from evals.judge import create_judge
from evals.seed import document_frequency, draft_retrieval_rows
from evals.seed_questions import (
    draft_questions,
    leaf_categories,
    openai_question_writer,
    plan_seeds,
)
from evals.summary import SuiteResult, check_gates, format_summary, load_minimums
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import build_graph, checkpoint_serializer, prompt_versions
from shopassist.agents.specs import SPECS
from shopassist.agents.worker import build_worker
from shopassist.config import MissingAPIKeyError, Settings
from shopassist.infra import db, qdrant
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.ingestion.loaders import load_reviews
from shopassist.llm.gateway import LLMGateway, create_gateway, prepare_litellm_import
from shopassist.main import build_dependencies, search_providers
from shopassist.observability.logging import configure_logging
from shopassist.retrieval.embedder import CachedEmbedder
from shopassist.retrieval.hybrid import QdrantHybridRetriever
from shopassist.retrieval.rerank import RERANK_MODEL, NoopReranker
from shopassist.services.catalog_service import CatalogService

EVALS = Path(__file__).parent
DATASETS = EVALS / "datasets"
THRESHOLDS = EVALS / "thresholds.yaml"
SUMMARY = EVALS / "out" / "summary.md"
SEARCH_QUERIES = EVALS / "out" / "search_queries.jsonl"  # the trajectories' searches, for E4
# Every judge verdict of the last generation run, and a person's labels for a sample of them.
JUDGE_VERDICTS = EVALS / "out" / "judge_verdicts.jsonl"
JUDGE_LABELS = EVALS / "out" / "judge_labels.jsonl"
# The sampled verdicts, kept apart: a later generation run rewrites JUDGE_VERDICTS.
JUDGE_KEY = EVALS / "out" / "judge_key.jsonl"
SUITES = ("retrieval", "routing", "tool_calls", "generation")
DATASET_FILES = {
    "retrieval": DATASETS / "retrieval.jsonl",
    "routing": DATASETS / "routing.jsonl",
    "tool_calls": DATASETS / "tool_calls.jsonl",
    "generation": DATASETS / "generation.jsonl",
    # Not in SUITES: these run only when named with --suite-filter. A default run never scores
    # the frozen held-out sets or the frozen benchmark (docs/decisions.md, held-out evals and
    # evals v2), `turns` measures cost and latency rather than quality, and `trajectories` runs
    # every scenario three times on the full app, too slow and costly for every run.
    "routing_holdout": DATASETS / "routing_holdout.jsonl",
    "tool_calls_holdout": DATASETS / "tool_calls_holdout.jsonl",
    "routing_benchmark": DATASETS / "routing_benchmark.jsonl",
    "turns": DATASETS / "turns.jsonl",
    "trajectories": DATASETS / "trajectories.jsonl",
}
# The smoke suite runs the first N rows of each dataset (None: every row).
SMOKE_ROWS: dict[str, int | None] = {
    "retrieval": 50,
    "routing": None,  # the adversarial rows come last, and smoke must score them
    "tool_calls": 60,
    "generation": 30,
    "routing_holdout": 60,
    "tool_calls_holdout": 45,
    "routing_benchmark": None,
    "turns": None,
    "trajectories": None,
}
SEED_ROWS = {"retrieval": 150, "generation": 100}
EVAL_USER = "user:evals"  # the generation suite's turns run as this user, on new threads
OPENAI_RETRIES = 3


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
    """Run the suites, write and print the summary, and return 1 if a gate failed."""
    names = args.suite_filter or SUITES
    results = [await _run_suite(settings, name, args) for name in names]
    metrics = {name: value for result in results for name, value in result.metrics.items()}
    gates = check_gates(metrics, load_minimums(THRESHOLDS))
    summary = format_summary(args.suite, results, gates)
    SUMMARY.parent.mkdir(exist_ok=True)
    SUMMARY.write_text(summary, encoding="utf-8")
    sys.stdout.write(summary)
    return 0 if all(gate.passed for gate in gates) else 1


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


class CalibrationInputError(Exception):
    """The verdicts or labels `calibrate-judge` needs are missing or incomplete."""


def calibrate_judge(sample: int | None) -> str:
    """Write a labeling sample, or compare a finished one with the judge's verdicts."""
    if sample is not None:
        if not JUDGE_VERDICTS.exists():
            msg = f"no {JUDGE_VERDICTS}: run --suite-filter generation first"
            raise CalibrationInputError(msg)
        if JUDGE_LABELS.exists():
            msg = f"{JUDGE_LABELS} exists; move it away to draw a new sample"
            raise CalibrationInputError(msg)
        records = _read_jsonl(JUDGE_VERDICTS)
        items = calibration.sample_items(records, sample)
        sampled = {item["id"] for item in items}
        key = [r for r in records if r["id"] in sampled]
        JUDGE_KEY.write_text("".join(json.dumps(r) + "\n" for r in key), encoding="utf-8")
        JUDGE_LABELS.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
        return f"wrote {len(items)} items to {JUDGE_LABELS}: set each `human` to true or false"
    if not JUDGE_LABELS.exists() or not JUDGE_KEY.exists():
        msg = f"no {JUDGE_LABELS}: draw a sample with --sample N and label it first"
        raise CalibrationInputError(msg)
    try:
        return calibration.format_report(_read_jsonl(JUDGE_KEY), _read_jsonl(JUDGE_LABELS))
    except ValueError as exc:
        raise CalibrationInputError(str(exc)) from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _parse_positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        msg = "must be 1 or more"
        raise argparse.ArgumentTypeError(msg)
    return number


async def _run_suite(settings: Settings, name: str, args: argparse.Namespace) -> SuiteResult:  # noqa: PLR0911 - one return per suite
    limit = SMOKE_ROWS[name] if args.suite == "smoke" else None
    path = DATASET_FILES[name]
    if name == "retrieval":
        rows = load_rows(path, limit)
        modes, report = await run_retrieval(settings, rows, args.collection_version)
        metrics = {
            f"retrieval.{mode}.{k}": v for mode, values in modes.items() for k, v in values.items()
        }
        return SuiteResult(name, metrics, f"{len(rows)} queries\n\n{report}")
    if settings.llm.fake:
        return SuiteResult(name, {}, "skipped: it evaluates real models (LLM__FAKE=true)")
    experiment = _experiment(settings, name, args.suite)
    if name.startswith("routing"):
        return await run_routing(settings, name, routing.load_rows(path, limit), experiment)
    if name.startswith("tool_calls"):
        return await run_tool_calls(settings, name, tool_calls.load_rows(path, limit), experiment)
    if name == "turns":
        return await run_turns(settings, turns.load_rows(path, limit), experiment)
    if name == "trajectories":
        return await run_trajectories(settings, trajectories.load_rows(path, limit), experiment)
    return await run_generation(settings, generation.load_rows(path, limit), experiment)


def _experiment(settings: Settings, suite: str, size: str) -> Experiment | None:
    key = _secret_value(settings.langsmith_api_key)
    if not key:
        return None
    metadata = {
        "prompt_versions": prompt_versions(),
        "version": settings.app_version,
        "judge_model": settings.evals.judge_model,
    }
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
    gateway = _gateway(settings)
    workers = {agent: build_worker(SPECS[agent], gateway) for agent in {row.agent for row in rows}}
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


async def run_generation(
    settings: Settings, rows: Sequence[generation.GenerationRow], experiment: Experiment | None
) -> SuiteResult:
    """Answer each question with the whole production app (graph, services, search) on the
    eval environment's data, and have the judge check each answer.
    """
    judge = create_judge(settings)
    async with (
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as qdrant_client,
        search_providers(settings) as providers,
    ):
        checkpointer = InMemorySaver(serde=checkpoint_serializer())
        graph = build_graph(_gateway(settings), settings.agent, checkpointer)
        deps = build_dependencies(settings, pool, qdrant_client, providers, graph)

        def new_context() -> RequestContext:
            return deps.request_context(EVAL_USER, uuid4())

        run_row = partial(generation.run_row, graph, new_context, judge.claims, judge.meets_rubric)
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
    """Measure each row's last turn with the whole production app on the eval environment's
    data, one row at a time, so turn times don't include waiting on other rows.
    """
    async with (
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as qdrant_client,
        search_providers(settings) as (embedder, sparse, reranker),
    ):
        timed = TimedReranker(reranker)
        checkpointer = InMemorySaver(serde=checkpoint_serializer())
        graph = build_graph(_gateway(settings), settings.agent, checkpointer)
        deps = build_dependencies(settings, pool, qdrant_client, (embedder, sparse, timed), graph)

        def new_context() -> RequestContext:
            # A new shopper per row, so every cart starts empty.
            return deps.request_context(f"user:turns-{uuid4().hex[:12]}", uuid4())

        run_row = partial(turns.run_row, graph, new_context, timed, _rerank_usd_per_call())
        results, experiment_name = await run_rows(
            rows, run_row, turns.scores, experiment, max_concurrency=1
        )
    report = turns.format_report(results, timed.latencies_ms)
    return _suite_result("turns", turns.metrics(results), report, experiment_name, len(rows))


async def run_trajectories(
    settings: Settings, rows: Sequence[trajectories.ScenarioRow], experiment: Experiment | None
) -> SuiteResult:
    """Run each scenario on the whole production app, three times, and grade the cart and
    reservations it leaves in Postgres; writes every product search to `SEARCH_QUERIES`.
    """
    judge = create_judge(settings)
    async with (
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as qdrant_client,
        search_providers(settings) as providers,
    ):
        checkpointer = InMemorySaver(serde=checkpoint_serializer())
        graph = build_graph(_gateway(settings), settings.agent, checkpointer)
        deps = build_dependencies(settings, pool, qdrant_client, providers, graph)

        def new_context() -> RequestContext:
            # A new shopper per run, so every cart starts empty and holds no reservations.
            return deps.request_context(f"user:trajectory-{uuid4().hex[:12]}", uuid4())

        async def read_and_release(user_id: str) -> trajectories.FinalState:
            """The run's final state; then its holds are released, or the stock they take
            would make a later run's reservation fail (they last until they expire).
            """
            cart = await deps.carts.get(user_id)
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_ACTIVE_RESERVATIONS, (user_id,))
                held = {row["asin"]: int(row["quantity"]) for row in await cur.fetchall()}
                await cur.execute(_RELEASE_RESERVATIONS, (user_id,))
            return trajectories.FinalState({i.asin: i.quantity for i in cart.items}, held)

        run_row = partial(
            trajectories.run_row, graph, new_context, read_and_release, judge.meets_rubric
        )
        results, experiment_name = await run_rows(rows, run_row, trajectories.scores, experiment)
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
_RELEASE_RESERVATIONS = """
UPDATE inventory.reservations SET status = 'released' WHERE user_id = %s AND status = 'active'
"""


def _rerank_usd_per_call() -> float:
    """Cohere's price for one rerank call, from LiteLLM's price list (the app calls Cohere
    directly, so no response carries it).
    """
    prepare_litellm_import()
    import litellm

    return float(litellm.model_cost[RERANK_MODEL]["input_cost_per_query"])


def _gateway(settings: Settings) -> LLMGateway:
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
    settings: Settings, rows: Sequence[RetrievalRow], collection_version: int | None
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
    report = (
        f"collection: {products}\n\n{format_table(results)}\n\n"
        f"rerank latency ms: {json.dumps({k: round(v) for k, v in latency.items()})}"
    )
    return results, report


async def generate_seed(settings: Settings, kind: str, rows: int | None) -> str:
    """Draft `kind`'s dataset from the catalog and overwrite its JSONL file."""
    # There's no offline seed model, so `LLM__FAKE=true` doesn't waive the key. Without one,
    # the SDK would read OPENAI_API_KEY from the environment itself, bypassing `Settings`.
    api_key = _secret_value(settings.openai_api_key)
    if not api_key:
        msg = "generate-seed calls the real seed model: set OPENAI_API_KEY"
        raise MissingAPIKeyError(msg)
    count = rows or SEED_ROWS[kind]
    dropped = 0
    async with (
        AsyncOpenAI(api_key=api_key, max_retries=OPENAI_RETRIES) as client,
        db.create_pool(settings.db) as pool,
    ):
        catalog, model = CatalogRepository(pool), settings.evals.seed_model
        drafted: Sequence[BaseModel]
        if kind == "retrieval":
            drafted, dropped = await draft_retrieval_rows(catalog, client, model, count)
        else:
            drafted, dropped = await _draft_generation_rows(settings, catalog, client, count)
    path = DATASET_FILES[kind]
    path.write_text("".join(row.model_dump_json() + "\n" for row in drafted), encoding="utf-8")
    # `dropped`: rows whose every draft failed its checks (evals/seed.py and seed_questions.py).
    return json.dumps({"rows": len(drafted), "dropped": dropped, "path": str(path)})


async def _draft_generation_rows(
    settings: Settings, catalog: CatalogRepository, client: AsyncOpenAI, count: int
) -> tuple[list[generation.GenerationRow], int]:
    """The answer-quality questions, from the catalog and the same reviews the index holds."""
    products = await catalog.get_many(await catalog.list_asins())
    reviews = load_reviews(
        Path(settings.data.reviews_path), settings.ingest.max_reviews_per_product
    ).by_product
    seeds = plan_seeds(products, reviews, leaf_categories(Path(settings.data.products_path)), count)
    write = openai_question_writer(client, settings.evals.seed_model)
    drafts = await draft_questions(seeds, write, document_frequency(products.values()))
    rows = [row for row in drafts if row is not None]
    return rows, len(drafts) - len(rows)


def _product_search(service: CatalogService) -> SearchFn:
    async def search(query: str) -> list[str]:
        return [p.asin for p in await service.search_products(query, top_k=TOP_K)]

    return search


def _secret_value(secret: SecretStr | None) -> str | None:
    return secret.get_secret_value() if secret else None


if __name__ == "__main__":
    sys.exit(main())
