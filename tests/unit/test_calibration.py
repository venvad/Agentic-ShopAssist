import pytest

from evals.calibration import agreement, format_report, sample_items


def _records(kind: str, yes: int, no: int) -> list[dict[str, object]]:
    verdicts = [True] * yes + [False] * no
    return [{"id": f"{kind}-{i}", "kind": kind, "judge": v} for i, v in enumerate(verdicts)]


def test_agreement_reports_precision_recall_and_kappa() -> None:
    # judge yes on 6, person yes on 5; both yes on 4, both no on 3 (10 items, 7 agreed).
    pairs = [(True, True)] * 4 + [(True, False)] * 2 + [(False, True)] + [(False, False)] * 3

    result = agreement(pairs)

    assert (result.items, result.agreed, result.judge_yes, result.human_yes) == (10, 7, 6, 5)
    assert result.precision == pytest.approx(4 / 6)
    assert result.recall == pytest.approx(4 / 5)
    # chance agreement: 0.6 * 0.5 + 0.4 * 0.5 = 0.5, so κ = (0.7 - 0.5) / 0.5.
    assert result.kappa == pytest.approx(0.4)


def test_two_raters_who_always_say_yes_agree_perfectly() -> None:
    result = agreement([(True, True)] * 3)

    assert (result.kappa, result.precision, result.recall) == (1.0, 1.0, 1.0)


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

    assert "| all | 2 | 0.500 | 0.000 | - |" in report
    assert "- rubric-0 (rubric): judge True, person False: Says 30 hours." in report
    with pytest.raises(ValueError, match="1 items still need"):
        format_report(records, [labels[0], {**labels[1], "human": None}])
