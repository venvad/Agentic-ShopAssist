"""Runs a suite's rows, as a LangSmith experiment when there's a LangSmith key (spec §13).

In an experiment each row is a traced run whose child runs are the agents' own (the graph runs
inside it), and each row's scores are its feedback, so LangSmith's mean of a score is the
suite's metric (the mean of `correct` is routing accuracy) and failing rows open as traces.
"""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langsmith import Client
from langsmith.schemas import Example, Run
from pydantic import BaseModel

MAX_CONCURRENCY = 5  # rows in flight at once, well inside the providers' rate limits


@dataclass(frozen=True, slots=True)
class Experiment:
    client: Client
    suite: str  # e.g. "routing"
    size: str  # "smoke" or "full"
    metadata: Mapping[str, object]  # recorded with the experiment, e.g. prompt versions


async def run_rows[Row: BaseModel, Result](
    rows: Sequence[Row],
    run_row: Callable[[Row], Awaitable[Result]],
    scores: Callable[[Result], Mapping[str, float]],
    experiment: Experiment | None,
    max_concurrency: int = MAX_CONCURRENCY,
) -> tuple[list[Result], str | None]:
    """Run every row, `max_concurrency` at a time, and return the results in row order.

    With an experiment, also returns its name. A row that raises fails the run either way.
    """
    if experiment is None:
        semaphore = asyncio.Semaphore(max_concurrency)

        async def bounded(row: Row) -> Result:
            async with semaphore:
                return await run_row(row)

        return list(await asyncio.gather(*(bounded(row) for row in rows))), None

    results: dict[int, Result] = {}

    async def target(inputs: dict[str, Any]) -> dict[str, float]:
        index = inputs["row"]
        results[index] = await run_row(rows[index])
        return dict(scores(results[index]))

    dataset = await asyncio.to_thread(_upload_dataset, experiment.client, experiment.suite, rows)
    outcome = await experiment.client.aevaluate(
        target,
        data=dataset,
        evaluators=[_scores_as_feedback],
        experiment_prefix=f"{experiment.suite}-{experiment.size}",
        metadata=dict(experiment.metadata),
        max_concurrency=max_concurrency,
    )
    # Runs and feedback upload from a background thread; wait for them before the CLI exits.
    await asyncio.to_thread(experiment.client.flush)
    if missing := [i for i in range(len(rows)) if i not in results]:
        msg = f"{experiment.suite}: rows {missing} failed; see experiment {outcome.experiment_name}"
        raise RuntimeError(msg)
    return [results[i] for i in range(len(rows))], outcome.experiment_name


def _scores_as_feedback(run: Run, example: Example) -> dict[str, list[dict[str, Any]]]:
    return {"results": [{"key": k, "score": v} for k, v in (run.outputs or {}).items()]}


def _upload_dataset(client: Client, suite: str, rows: Sequence[BaseModel]) -> str:
    """The LangSmith dataset holding exactly these rows, created on first use.

    It's named by a hash of the rows, so editing the JSONL file makes a new dataset and two
    experiments on the same dataset always ran the same rows.
    """
    inputs = [{"row": i, **row.model_dump(mode="json")} for i, row in enumerate(rows)]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:8]
    name = f"shopassist-{suite}-{len(rows)}-{digest}"
    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(name, description=f"evals/datasets: {suite} rows")
        client.create_examples(dataset_id=dataset.id, examples=[{"inputs": i} for i in inputs])
    return name
