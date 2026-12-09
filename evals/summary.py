"""Gates and `summary.md`: which metrics passed their minimum, and every suite's report."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

Z_95 = 1.96


@dataclass(frozen=True, slots=True)
class SuiteResult:
    name: str
    metrics: dict[str, float]  # named "<suite>.<metric>", e.g. "routing.accuracy"
    report: str
    experiment: str | None = None  # the LangSmith experiment, when results were uploaded
    # How many rows each pass-rate metric averages over, so the summary can give its interval.
    rows: dict[str, int] = field(default_factory=dict)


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


def wilson_interval(rate: float, rows: int) -> tuple[float, float]:
    """The 95% Wilson score interval of a pass rate over `rows` rows.

    Unlike the normal approximation, it stays inside [0, 1] and has a width at 0 and 1, where
    small eval sets usually land.
    """
    if rows == 0:
        return (0.0, 1.0)
    z2 = Z_95**2
    centre = (rate + z2 / (2 * rows)) / (1 + z2 / rows)
    margin = Z_95 * math.sqrt(rate * (1 - rate) / rows + z2 / (4 * rows**2)) / (1 + z2 / rows)
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def format_interval(rate: float, rows: int) -> str:
    low, high = wilson_interval(rate, rows)
    return f"{low:.3f}-{high:.3f}"


def format_summary(size: str, results: Sequence[SuiteResult], gates: Sequence[Gate]) -> str:
    """Markdown: every metric with its interval and gate, the LangSmith experiments, then each
    suite's report.
    """
    gated = {gate.metric: gate for gate in gates}
    failed = [gate.metric for gate in gates if not gate.passed]
    verdict = f"**FAILED**: {', '.join(failed)}" if failed else "**passed**"
    lines = [
        f"# Eval summary ({size})",
        "",
        verdict,
        "",
        "| metric | value | 95% interval | rows | minimum | result |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        for name, value in result.metrics.items():
            gate = gated.get(name)
            minimum, outcome = (
                (f"{gate.minimum:.2f}", "pass" if gate.passed else "FAIL") if gate else ("-", "-")
            )
            rows = result.rows.get(name)
            interval = format_interval(value, rows) if rows else "-"
            lines.append(
                f"| {name} | {value:.3f} | {interval} | {rows or '-'} | {minimum} | {outcome} |"
            )
    if experiments := [r for r in results if r.experiment]:
        lines += [
            "",
            "LangSmith experiments:",
            *(f"- {r.name}: `{r.experiment}`" for r in experiments),
        ]
    for result in results:
        lines += ["", f"## {result.name}", "", result.report]
    return "\n".join(lines) + "\n"
