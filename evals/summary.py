"""Gates and `summary.md`: which metrics passed their minimum, and every suite's report."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class SuiteResult:
    name: str
    metrics: dict[str, float]  # named "<suite>.<metric>", e.g. "routing.accuracy"
    report: str
    experiment: str | None = None  # the LangSmith experiment, when results were uploaded


@dataclass(frozen=True, slots=True)
class Gate:
    metric: str
    minimum: float
    value: float

    @property
    def passed(self) -> bool:
        return self.value >= self.minimum


def load_minimums(path: Path) -> dict[str, float]:
    minimums: dict[str, float] = yaml.safe_load(path.read_text(encoding="utf-8"))["minimums"]
    return minimums


def check_gates(metrics: Mapping[str, float], minimums: Mapping[str, float]) -> list[Gate]:
    """A gate for each minimum whose metric this run measured; a suite that didn't run (filtered
    out, or skipped offline) has nothing to gate.
    """
    return [
        Gate(name, minimum, metrics[name]) for name, minimum in minimums.items() if name in metrics
    ]


def format_summary(size: str, results: Sequence[SuiteResult], gates: Sequence[Gate]) -> str:
    """Markdown: every metric with its gate, the LangSmith experiments, then each suite's report."""
    gated = {gate.metric: gate for gate in gates}
    failed = [gate.metric for gate in gates if not gate.passed]
    verdict = f"**FAILED**: {', '.join(failed)}" if failed else "**passed**"
    lines = [f"# Eval summary ({size})", "", verdict, "", "| metric | value | minimum | result |"]
    lines.append("|---|---|---|---|")
    for result in results:
        for name, value in result.metrics.items():
            gate = gated.get(name)
            minimum, outcome = (
                (f"{gate.minimum:.2f}", "pass" if gate.passed else "FAIL") if gate else ("-", "-")
            )
            lines.append(f"| {name} | {value:.3f} | {minimum} | {outcome} |")
    if experiments := [r for r in results if r.experiment]:
        lines += [
            "",
            "LangSmith experiments:",
            *(f"- {r.name}: `{r.experiment}`" for r in experiments),
        ]
    for result in results:
        lines += ["", f"## {result.name}", "", result.report]
    return "\n".join(lines) + "\n"
