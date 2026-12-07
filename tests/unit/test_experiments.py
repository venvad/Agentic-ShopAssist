"""Running rows locally, and as a LangSmith experiment against a fake client."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from pydantic import BaseModel

from evals.experiments import Experiment, run_rows


class Row(BaseModel):
    n: int


@dataclass
class FakeClient:
    """Keeps datasets in memory; `aevaluate` runs the target on each example the way LangSmith
    does: a row that raises is recorded as an error and the rest still run.
    """

    datasets: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    created: list[str] = field(default_factory=list)
    feedback: list[dict[str, Any]] = field(default_factory=list)
    flushed: bool = False

    def has_dataset(self, *, dataset_name: str) -> bool:
        return dataset_name in self.datasets

    def create_dataset(self, name: str, description: str) -> SimpleNamespace:
        self.created.append(name)
        self.datasets[name] = []
        return SimpleNamespace(id=name)

    def create_examples(self, *, dataset_id: str, examples: list[dict[str, Any]]) -> None:
        self.datasets[dataset_id] += [example["inputs"] for example in examples]

    async def aevaluate(
        self,
        target: Callable[[dict[str, Any]], Awaitable[dict[str, float]]],
        *,
        data: str,
        evaluators: list[Callable[..., dict[str, Any]]],
        **kwargs: Any,
    ) -> SimpleNamespace:
        # Out of order, as concurrent rows finish.
        for inputs in reversed(self.datasets[data]):
            try:
                outputs = await target(inputs)
            except ValueError:
                continue
            run = SimpleNamespace(outputs=outputs)
            for evaluator in evaluators:
                self.feedback += evaluator(run, SimpleNamespace(inputs=inputs))["results"]
        return SimpleNamespace(experiment_name=f"{kwargs['experiment_prefix']}-{uuid4().hex[:8]}")

    def flush(self) -> None:
        self.flushed = True


async def double(row: Row) -> int:
    return row.n * 2


def score(result: int) -> dict[str, float]:
    return {"value": float(result)}


def _experiment(client: FakeClient) -> Experiment:
    return Experiment(client, "routing", "smoke", {"version": "test"})  # type: ignore[arg-type]


async def test_rows_run_concurrently_and_come_back_in_order() -> None:
    results, experiment = await run_rows([Row(n=i) for i in range(12)], double, score, None)

    assert (results, experiment) == ([i * 2 for i in range(12)], None)


async def test_an_experiment_returns_rows_in_order_and_records_their_scores() -> None:
    client = FakeClient()

    results, name = await run_rows(
        [Row(n=1), Row(n=2), Row(n=3)], double, score, _experiment(client)
    )

    assert results == [2, 4, 6]
    assert name is not None
    assert name.startswith("routing-smoke-")
    assert sorted(f["score"] for f in client.feedback) == [2.0, 4.0, 6.0]
    assert {f["key"] for f in client.feedback} == {"value"}
    assert client.flushed


async def test_the_dataset_is_created_once_per_set_of_rows() -> None:
    client = FakeClient()
    rows = [Row(n=1), Row(n=2)]

    await run_rows(rows, double, score, _experiment(client))
    await run_rows(rows, double, score, _experiment(client))
    await run_rows([*rows, Row(n=3)], double, score, _experiment(client))

    [first, edited] = client.created
    assert first.startswith("shopassist-routing-2-")
    assert edited.startswith("shopassist-routing-3-")
    assert client.datasets[first] == [{"row": 0, "n": 1}, {"row": 1, "n": 2}]


async def test_a_row_that_fails_in_the_experiment_fails_the_run() -> None:
    async def fail_on_two(row: Row) -> int:
        if row.n == 2:
            msg = "the model call failed"
            raise ValueError(msg)
        return row.n

    client = FakeClient()

    with pytest.raises(RuntimeError, match=r"routing: rows \[1\] failed; see experiment routing"):
        await run_rows([Row(n=1), Row(n=2), Row(n=3)], fail_on_two, score, _experiment(client))
