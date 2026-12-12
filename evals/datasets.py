"""Dataset selection, validated JSONL input and dataset preparation."""

import json
from collections.abc import Sequence
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel

from evals.evaluators import generation
from evals.seed import document_frequency, draft_retrieval_rows
from evals.seed_questions import (
    draft_questions,
    leaf_categories,
    openai_question_writer,
    plan_seeds,
)
from shopassist.config import MissingAPIKeyError, Settings
from shopassist.infra import db
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.ingestion.loaders import load_reviews

DATASETS = Path(__file__).parent / "datasets"
SUITES = ("retrieval", "routing", "tool_calls", "generation")
# The smoke suite runs the first N rows of each dataset (None: every row).
SMOKE_ROWS: dict[str, int | None] = {
    "retrieval": 50,
    "routing": None,  # the adversarial rows come last, and smoke must score them
    "tool_calls": 60,
    "generation": 30,
    "retrieval_needs": None,
    "turns": None,
    "trajectories": None,
}
SEED_ROWS = {"retrieval": 150, "generation": 100}
DATASET_FILES = {name: DATASETS / f"{name}.jsonl" for name in SMOKE_ROWS}


def load_rows[Row: BaseModel](model: type[Row], path: Path, limit: int | None = None) -> list[Row]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()][:limit]


async def generate_seed(settings: Settings, kind: str, rows: int | None) -> str:
    """Draft `kind`'s dataset from the catalog and overwrite its JSONL file."""
    # There's no offline seed model, so `LLM__FAKE=true` doesn't waive the key. Without one,
    # the SDK would read OPENAI_API_KEY from the environment itself, bypassing `Settings`.
    api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
    if not api_key:
        msg = "generate-seed calls the real seed model: set OPENAI_API_KEY"
        raise MissingAPIKeyError(msg)
    count = rows or SEED_ROWS[kind]
    dropped = 0
    async with (
        AsyncOpenAI(api_key=api_key, max_retries=3) as client,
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
