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
    skipped: bool = False


@dataclass(frozen=True, slots=True)
class Gate:
    metric: str
    minimum: float
    value: float | None

    @property
    def passed(self) -> bool:
        return self.value is not None and self.value >= self.minimum


def load_minimums(path: Path) -> dict[str, float]:
    minimums: dict[str, float] = yaml.safe_load(path.read_text(encoding="utf-8"))["minimums"]
    return minimums


def check_gates(results: Sequence[SuiteResult], minimums: Mapping[str, float]) -> list[Gate]:
    """A missing grade in a selected suite still counts against the run."""
    return [
        Gate(metric, minimum, result.metrics.get(metric))
        for result in results
        if not result.skipped
        for metric, minimum in minimums.items()
        if metric.startswith(f"{result.name}.")
    ]


def _issues(results: Sequence[SuiteResult], gates: Sequence[Gate]) -> list[str]:
    """List every reason the requested evaluation is incomplete or failed."""
    failed = [g.metric for g in gates if g.value is not None and not g.passed]
    ungraded = [g.metric for g in gates if g.value is None]
    skipped = [r.name for r in results if r.skipped]
    gated_suites = {g.metric.partition(".")[0] for g in gates}
    ungraded.extend(
        r.name for r in results if not r.skipped and not r.metrics and r.name not in gated_suites
    )
    return [
        f"**{label}**: {', '.join(names)}"
        for label, names in (("FAILED", failed), ("UNGRADED", ungraded), ("SKIPPED", skipped))
        if names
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


def summarize(
    size: str, results: Sequence[SuiteResult], minimums: Mapping[str, float]
) -> tuple[str, bool]:
    """Build the Markdown report and CLI verdict from the same gate results."""
    gates = check_gates(results, minimums)
    gated = {gate.metric: gate for gate in gates}
    issues = _issues(results, gates)
    status = "**passed**" if gates else "**completed** (no gates)"
    if issues:
        status = "\n\n".join(issues)
    lines = [
        f"# Eval summary ({size})",
        "",
        status,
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
    # Surface gated metrics whose suite ran but produced no grade, so they aren't hidden in prose.
    lines.extend(
        f"| {gate.metric} | - | - | - | {gate.minimum:.2f} | MISSING |"
        for gate in gates
        if gate.value is None
    )
    if experiments := [r for r in results if r.experiment]:
        lines += [
            "",
            "LangSmith experiments:",
            *(f"- {r.name}: `{r.experiment}`" for r in experiments),
        ]
    for result in results:
        lines += ["", f"## {result.name}", "", result.report]
    return "\n".join(lines) + "\n", not issues
