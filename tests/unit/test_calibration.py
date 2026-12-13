import json
from pathlib import Path

import pytest

from evals import calibration
from evals.calibration import agreement, calibrate_judge, format_report, sample_items


def _records(kind: str, yes: int, no: int) -> list[dict[str, object]]:
    verdicts = [True] * yes + [False] * no
    return [{"id": f"{kind}-{i}", "kind": kind, "judge": v} for i, v in enumerate(verdicts)]


def test_agreement_reports_precision_recall_specificity_and_kappa() -> None:
    # judge yes on 6, person yes on 5; both yes on 4, both no on 3 (10 items, 7 agreed).
    pairs = [(True, True)] * 4 + [(True, False)] * 2 + [(False, True)] + [(False, False)] * 3

    result = agreement(pairs)

    assert (result.items, result.agreed, result.judge_yes, result.human_yes) == (10, 7, 6, 5)
    assert result.agreement == pytest.approx(0.7)
    assert result.precision == pytest.approx(4 / 6)
    assert result.recall == pytest.approx(4 / 5)
    assert result.specificity == pytest.approx(3 / 5)
    # chance agreement: 0.6 * 0.5 + 0.4 * 0.5 = 0.5, so κ = (0.7 - 0.5) / 0.5.
    assert result.kappa == pytest.approx(0.4)


def test_two_raters_who_always_say_yes_agree_perfectly() -> None:
    result = agreement([(True, True)] * 3)

    assert (result.kappa, result.precision, result.recall, result.specificity) == (
        1.0,
        1.0,
        1.0,
        None,
    )


def test_stratified_weights_correct_oversampled_nos_in_agreement_specificity_and_kappa() -> None:
    # Population: 98 judge=yes, 2 judge=no. Sample: 18 yes (15 TP, 3 FP), 7 no (1 FN, 6 TN).
    records = [
        {"id": f"c-y-{i}", "kind": "claim", "judge": True, "population": {"yes": 98, "no": 2}}
        for i in range(18)
    ] + [
        {"id": f"c-n-{i}", "kind": "claim", "judge": False, "population": {"yes": 98, "no": 2}}
        for i in range(7)
    ]
    labels = [
        {"id": f"c-y-{i}", "kind": "claim", "claim": "x", "human": i < 15} for i in range(18)
    ] + [{"id": f"c-n-{i}", "kind": "claim", "claim": "x", "human": i == 0} for i in range(7)]

    report = format_report(records, labels)

    # Population-weighted: precision stays 15/18 (0.833), specificity drops to ~0.095, κ ~0.14.
    assert "| claim | 25 | 0.834 | 0.833 | 0.997 | 0.095 | 0.140 | 18 | 16 |" in report


def test_the_sample_splits_kinds_takes_the_judges_rarer_nos_and_hides_its_verdict() -> None:
    records = _records("rubric", yes=20, no=2) + _records("claim", yes=30, no=10)

    items = sample_items(records, 10)

    assert len(items) == 10
    assert all("judge" not in item and item["human"] is None for item in items)
    judged = {r["id"]: r["judge"] for r in records}
    rubric = [i for i in items if i["kind"] == "rubric"]
    claim = [i for i in items if i["kind"] == "claim"]
    assert (len(rubric), len(claim)) == (5, 5)
    # Only 2 rubric no's exist, so both are taken; the claims get half no's.
    assert sum(not judged[i["id"]] for i in rubric) == 2
    assert sum(not judged[i["id"]] for i in claim) == 2
    assert items == sample_items(records, 10)


def test_calibrate_judge_records_population_counts_in_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verdicts_path = tmp_path / "judge_verdicts.jsonl"
    labels_path = tmp_path / "judge_labels.jsonl"
    key_path = tmp_path / "judge_key.jsonl"
    monkeypatch.setattr(calibration, "JUDGE_VERDICTS", verdicts_path)
    monkeypatch.setattr(calibration, "JUDGE_LABELS", labels_path)
    monkeypatch.setattr(calibration, "JUDGE_KEY", key_path)
    records = _records("rubric", yes=20, no=2) + _records("claim", yes=30, no=4)
    verdicts_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    calibrate_judge(sample=10)

    key = [json.loads(line) for line in key_path.read_text(encoding="utf-8").splitlines()]
    by_kind = {r["kind"]: r["population"] for r in key}
    assert by_kind == {"rubric": {"yes": 20, "no": 2}, "claim": {"yes": 30, "no": 4}}


def test_the_report_lists_disagreements_and_refuses_unlabeled_items() -> None:
    records = [
        {"id": "rubric-0", "kind": "rubric", "judge": True},
        {"id": "claim-0-0", "kind": "claim", "judge": False},
    ]
    labels = [
        {"id": "rubric-0", "kind": "rubric", "rubric": "Says 30 hours.", "human": False},
        {"id": "claim-0-0", "kind": "claim", "claim": "30 hours", "human": False},
    ]

    report = format_report(records, labels)

    assert "| all | 2 | 0.500 | 0.000 | - | 0.500 |" in report
    assert "- rubric-0 (rubric): judge True, person False: Says 30 hours." in report
    with pytest.raises(ValueError, match="1 items still need"):
        format_report(records, [labels[0], {**labels[1], "human": None}])
