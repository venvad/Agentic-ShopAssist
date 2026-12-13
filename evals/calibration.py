"""`calibrate-judge`: how far the judge's verdicts can be trusted, measured against a person's.

A generation run writes every verdict the judge gave (rubric and claim verdicts alike). A
seeded sample of them is copied to a labeling file without the judge's answer, so the person
labeling isn't swayed by it; once every item has a `human` true or false, the verdicts are
compared. "Yes" is the positive class: the reply meets its rubric, or the claim is supported.

Because the sample oversamples the judge's rarer "no" verdicts, `judge_key.jsonl` records each
kind's full population counts (`population: {yes, no}`) and `agreement` weights each stratum by
its inverse sampling rate (Horvitz-Thompson). Without weighting, agreement, recall, specificity
and Cohen's κ are severely skewed toward the oversampled stratum.
"""

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KINDS = ("rubric", "claim")
SAMPLE_SEED = 2028


@dataclass(frozen=True, slots=True)
class Agreement:
    items: int
    agreement: float  # population-weighted when stratum weights are provided
    precision: float | None  # None when the judge never said yes
    recall: float | None  # None when the person never said yes
    specificity: float | None  # None when the person never said no
    kappa: float
    judge_yes: int
    human_yes: int
    agreed: int


def sample_items(records: Sequence[Mapping[str, Any]], count: int) -> list[dict[str, Any]]:
    """Up to `count` items to label, split evenly between kinds, the judge's verdict removed.

    Within each kind, the judge's no's are taken first (they're rarer, and a sample of yes's
    alone can't estimate negative predictive value or recall), then yes's; the same records give
    the same sample every time.
    """
    rng = random.Random(SAMPLE_SEED)  # noqa: S311 - sampling, not security
    picked: list[Mapping[str, Any]] = []
    for kind in KINDS:
        quota = count // len(KINDS) + (count % len(KINDS) if kind == KINDS[0] else 0)
        of_kind = [r for r in records if r["kind"] == kind]
        nos = [r for r in of_kind if not r["judge"]]
        yeses = [r for r in of_kind if r["judge"]]
        rng.shuffle(nos)
        rng.shuffle(yeses)
        half = min(len(nos), quota // 2)
        picked += nos[:half] + yeses[: quota - half]
    rng.shuffle(picked)
    return [{**{k: v for k, v in r.items() if k != "judge"}, "human": None} for r in picked]


def agreement(
    pairs: Sequence[tuple[bool, bool]], weights: Sequence[float] | None = None
) -> Agreement:
    """Agreement between (judge, human) verdicts, optionally inverse-probability weighted."""
    n = len(pairs)
    sample_weights = [1.0] * n if weights is None else list(weights)
    if len(sample_weights) != n:
        msg = "weights must match pairs in length"
        raise ValueError(msg)
    total_w = sum(sample_weights)
    p11 = sum(w for (j, h), w in zip(pairs, sample_weights, strict=True) if j and h) / total_w
    p10 = sum(w for (j, h), w in zip(pairs, sample_weights, strict=True) if j and not h) / total_w
    p01 = sum(w for (j, h), w in zip(pairs, sample_weights, strict=True) if not j and h) / total_w
    p00 = (
        sum(w for (j, h), w in zip(pairs, sample_weights, strict=True) if not j and not h) / total_w
    )
    observed = p11 + p00
    p_judge_yes = p11 + p10
    p_human_yes = p11 + p01
    p_human_no = p10 + p00
    chance = p_judge_yes * p_human_yes + (1 - p_judge_yes) * p_human_no
    # Two raters who always say the same one thing agree perfectly, with nothing left to chance.
    kappa = 1.0 if chance == 1 else (observed - chance) / (1 - chance)
    return Agreement(
        items=n,
        agreement=observed,
        precision=p11 / p_judge_yes if p_judge_yes else None,
        recall=p11 / p_human_yes if p_human_yes else None,
        specificity=p00 / p_human_no if p_human_no else None,
        kappa=kappa,
        judge_yes=sum(j for j, _ in pairs),
        human_yes=sum(h for _, h in pairs),
        agreed=sum(j == h for j, h in pairs),
    )


def _stratum_weights(
    items: Sequence[Mapping[str, Any]], judged: Mapping[str, Mapping[str, Any]]
) -> list[float] | None:
    """Horvitz-Thompson weights per `(kind, judge)` stratum when records carry `population`."""
    if not all("population" in judged[i["id"]] for i in items):
        return None
    sampled = Counter((i["kind"], bool(judged[i["id"]]["judge"])) for i in items)
    populations: dict[str, Mapping[str, int]] = {}
    for item in items:
        populations.setdefault(item["kind"], judged[item["id"]]["population"])
    for kind, pop in populations.items():
        for verdict, key in ((True, "yes"), (False, "no")):
            if pop.get(key, 0) > 0 and sampled[(kind, verdict)] == 0:
                msg = f"cannot weight {kind}: population has {key} verdicts but sample has none"
                raise ValueError(msg)
    return [
        populations[i["kind"]]["yes" if judged[i["id"]]["judge"] else "no"]
        / sampled[(i["kind"], bool(judged[i["id"]]["judge"]))]
        for i in items
    ]


def format_report(records: Sequence[Mapping[str, Any]], labels: Sequence[Mapping[str, Any]]) -> str:
    """Agreement per kind and overall, then every item the judge and the person disagree on.

    Raises:
        ValueError: an item has no `human` label yet, isn't among the judge's verdicts, or
            a non-empty population stratum has no sampled items to weight.
    """
    judged = {r["id"]: r for r in records}
    missing = [item["id"] for item in labels if not isinstance(item.get("human"), bool)]
    if missing:
        msg = f"{len(missing)} items still need a `human` true or false, e.g. {missing[0]}"
        raise ValueError(msg)
    unknown = [item["id"] for item in labels if item["id"] not in judged]
    if unknown:
        msg = f"labels for verdicts this run doesn't have, e.g. {unknown[0]}"
        raise ValueError(msg)
    lines = [
        "| kind | items | agreement | precision | recall | specificity | κ "
        "| judge yes | human yes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for kind in (*KINDS, "all"):
        of_kind = [item for item in labels if kind in {"all", item["kind"]}]
        if not of_kind:
            continue
        pairs = [(judged[i["id"]]["judge"], i["human"]) for i in of_kind]
        result = agreement(pairs, _stratum_weights(of_kind, judged))
        lines.append(
            f"| {kind} | {result.items} | {result.agreement:.3f} "
            f"| {_value(result.precision)} | {_value(result.recall)} "
            f"| {_value(result.specificity)} | {result.kappa:.3f} "
            f"| {result.judge_yes} | {result.human_yes} |"
        )
    disagreements = [i for i in labels if judged[i["id"]]["judge"] != i["human"]]
    if disagreements:
        lines += ["", "disagreements (judge, then person):"]
        for item in disagreements:
            what = item.get("rubric") or item.get("claim")
            lines.append(
                f"- {item['id']} ({item['kind']}): judge {judged[item['id']]['judge']}, "
                f"person {item['human']}: {what}"
            )
    return "\n".join(lines)


def _value(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


# Every judge verdict of the last generation run, and a person's labels for a sample of them.
JUDGE_VERDICTS = Path(__file__).parent / "out" / "judge_verdicts.jsonl"
JUDGE_LABELS = Path(__file__).parent / "out" / "judge_labels.jsonl"
# The sampled verdicts, kept apart: a later generation run rewrites JUDGE_VERDICTS.
JUDGE_KEY = Path(__file__).parent / "out" / "judge_key.jsonl"


class CalibrationInputError(Exception):
    """The verdicts or labels `calibrate-judge` needs are missing or incomplete."""


def _population_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        kind: {
            "yes": sum(1 for r in records if r["kind"] == kind and r["judge"]),
            "no": sum(1 for r in records if r["kind"] == kind and not r["judge"]),
        }
        for kind in {r["kind"] for r in records}
    }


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
        items = sample_items(records, sample)
        sampled = {item["id"] for item in items}
        populations = _population_counts(records)
        key = [{**r, "population": populations[r["kind"]]} for r in records if r["id"] in sampled]
        JUDGE_KEY.write_text("".join(json.dumps(r) + "\n" for r in key), encoding="utf-8")
        JUDGE_LABELS.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
        return f"wrote {len(items)} items to {JUDGE_LABELS}: set each `human` to true or false"
    if not JUDGE_LABELS.exists() or not JUDGE_KEY.exists():
        msg = f"no {JUDGE_LABELS}: draw a sample with --sample N and label it first"
        raise CalibrationInputError(msg)
    try:
        return format_report(_read_jsonl(JUDGE_KEY), _read_jsonl(JUDGE_LABELS))
    except ValueError as exc:
        raise CalibrationInputError(str(exc)) from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
