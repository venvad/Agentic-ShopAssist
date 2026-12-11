import pytest
from langchain_core.messages import AIMessage, ToolCall

from evals.cli import DATASET_FILES, SMOKE_ROWS
from evals.evaluators.tool_calls import (
    ToolCallRow,
    args_match,
    format_report,
    load_rows,
    metrics,
    run_row,
    score_row,
)
from shopassist.agents.specs import SPECS
from shopassist.agents.worker import build_worker
from shopassist.llm.gateway import LLMGateway
from tests.fakes.llm import ScriptedChatModel, tool_call, tool_call_reply

REVIEWS_ROW = ToolCallRow(
    agent="qna",
    task="What do owners say about B0AAAAAAAA and B0BBBBBBBB?",
    expected_tool="search_reviews",
    expected_args_subset={"asins": ["B0AAAAAAAA", "B0BBBBBBBB"]},
)


def test_scalar_arguments_match_call_to_expected_tool() -> None:
    found = [tool_call("search_products", "c1", query="earbuds", max_price=25.0)]

    assert args_match(found, "search_products", {"max_price": 25})
    assert not args_match(found, "search_products", {"max_price": 30})
    assert not args_match(found, "search_reviews", {})


def test_list_arguments_may_be_split_across_parallel_calls() -> None:
    split = [
        tool_call("search_reviews", "c1", query="q", asins=["B0AAAAAAAA"]),
        tool_call("search_reviews", "c2", query="q", asins=["B0BBBBBBBB"]),
    ]

    assert score_row(split, REVIEWS_ROW) == {"tool_accuracy": 1.0, "argument_match": 1.0}
    assert score_row(split[:1], REVIEWS_ROW) == {"tool_accuracy": 1.0, "argument_match": 0.0}


def test_list_of_dicts_matches_across_calls() -> None:
    calls = [
        tool_call("add_to_cart", "c1", items=[{"asin": "B0AAAAAAAA", "quantity": 2}]),
        tool_call("add_to_cart", "c2", items=[{"asin": "B0BBBBBBBB", "quantity": 1}]),
    ]
    expected = {
        "items": [
            {"asin": "B0AAAAAAAA", "quantity": 2},
            {"asin": "B0BBBBBBBB", "quantity": 1},
        ]
    }

    assert args_match(calls, "add_to_cart", expected)
    assert not args_match(calls[:1], "add_to_cart", expected)
    assert not args_match(calls, "add_to_cart", {"items": ["B0AAAAAAAA"]})


def test_an_argument_the_row_does_not_expect_misses() -> None:
    invented_filter = [tool_call("search_products", "c1", query="earbuds", max_price=10)]
    free_arguments_only = [tool_call("search_products", "c1", query="earbuds", top_k=10)]
    whole_removal = [tool_call("remove_from_cart", "c1", asin="B0AAAAAAAA", quantity=1)]
    null_quantity = [tool_call("remove_from_cart", "c1", asin="B0AAAAAAAA", quantity=None)]

    assert not args_match(invented_filter, "search_products", {})
    assert args_match(free_arguments_only, "search_products", {})
    assert not args_match(whole_removal, "remove_from_cart", {"asin": "B0AAAAAAAA"})
    assert args_match(null_quantity, "remove_from_cart", {"asin": "B0AAAAAAAA"})
    assert args_match(whole_removal, "remove_from_cart", {"asin": "B0AAAAAAAA", "quantity": 1})


def test_an_extra_or_repeated_item_misses_but_a_repeated_lookup_does_not() -> None:
    one_item = {"items": [{"asin": "B0AAAAAAAA", "quantity": 1}]}
    extra = [
        tool_call(
            "add_to_cart",
            "c1",
            items=[{"asin": "B0AAAAAAAA", "quantity": 1}, {"asin": "B0BBBBBBBB", "quantity": 1}],
        )
    ]
    twice = [
        tool_call("add_to_cart", "c1", items=[{"asin": "B0AAAAAAAA", "quantity": 1}]),
        tool_call("add_to_cart", "c2", items=[{"asin": "B0AAAAAAAA", "quantity": 1}]),
    ]
    two_questions = [
        tool_call("search_reviews", "c1", query="battery", asins=["B0AAAAAAAA", "B0BBBBBBBB"]),
        tool_call("search_reviews", "c2", query="comfort", asins=["B0AAAAAAAA", "B0BBBBBBBB"]),
    ]
    third_product = [
        tool_call("search_reviews", "c1", query="q", asins=["B0AAAAAAAA", "B0BBBBBBBB", "B0C"])
    ]

    assert not args_match(extra, "add_to_cart", one_item)
    assert not args_match(twice, "add_to_cart", one_item)
    assert score_row(two_questions, REVIEWS_ROW)["argument_match"] == 1.0
    assert score_row(third_product, REVIEWS_ROW)["argument_match"] == 0.0


def test_non_list_value_for_list_argument_misses_without_crashing() -> None:
    for value in (None, 7, "B0AAAAAAAA"):
        found = [tool_call("search_reviews", "c1", query="q", asins=value)]

        assert not args_match(found, "search_reviews", {"asins": ["B0AAAAAAAA"]})


def test_wrong_first_tool_scores_zero_on_both_metrics() -> None:
    wrong = [
        tool_call("search_products", "c1", query="q"),
        tool_call("search_reviews", "c2", query="q", asins=["B0AAAAAAAA", "B0BBBBBBBB"]),
    ]

    assert score_row(wrong, REVIEWS_ROW) == {"tool_accuracy": 0.0, "argument_match": 0.0}
    assert score_row([], REVIEWS_ROW) == {"tool_accuracy": 0.0, "argument_match": 0.0}


async def test_run_row_uses_first_reply_only_without_running_tools() -> None:
    first = tool_call_reply(tool_call("search_reviews", "c1", query="q", asins=["B0AAAAAAAA"]))
    model = ScriptedChatModel(replies=[first, AIMessage(content="never sent")])
    worker = build_worker(SPECS["qna"], LLMGateway({"agent-default": model}))

    results = [await run_row({"qna": worker}, REVIEWS_ROW)]

    assert len(model.sent) == 1
    assert results[0].scores == {"tool_accuracy": 1.0, "argument_match": 0.0}
    assert metrics(results) == {"tool_accuracy": 1.0, "argument_match": 0.0}
    report = format_report(results)
    assert "| qna | 1 | 1.000 | 0.000 | 0.000-0.793 |" in report
    assert 'expected search_reviews {"asins": ["B0AAAAAAAA", "B0BBBBBBBB"]}' in report


def test_each_dataset_row_accepts_a_schema_valid_expected_reply() -> None:
    for row in load_rows(DATASET_FILES["tool_calls"]):
        assert row.expected_tool in {t.name for t in SPECS[row.agent].tools} | {"WorkerResult"}
        args = dict(row.expected_args_subset)
        if row.expected_tool in {"search_products", "search_reviews"}:
            args["query"] = "earbuds"
        if row.expected_tool == "WorkerResult":
            args["summary"] = "Which product?"
        call = tool_call(row.expected_tool, "c1", **args)
        assert score_row([call], row)["argument_match"] == 1.0, row.task


@pytest.mark.parametrize(
    "calls",
    [
        [tool_call("get_cart", "c1"), tool_call("remove_from_cart", "c2", asin="A")],
        [tool_call("remove_from_cart", key, asin="A", quantity=1) for key in ("c1", "c2")],
        [tool_call("search_products", "c1")],
        [tool_call("search_products", "c1", query="earbuds", top_k=11)],
        [tool_call("WorkerResult", "c1", status="needs_user_input")],
        [tool_call("get_cart", "c1"), tool_call("get_cart", "c1")],
        [tool_call("get_cart", "")],
    ],
)
def test_first_tool_can_be_right_while_the_step_is_invalid(calls: list[ToolCall]) -> None:
    tool = calls[0]["name"]
    expected = {
        "remove_from_cart": {"asin": "A", "quantity": 1},
        "WorkerResult": {"status": "needs_user_input"},
    }
    row = ToolCallRow(
        agent="cart" if tool != "search_products" else "qna",
        task="test",
        expected_tool=tool,
        expected_args_subset=expected.get(tool, {}),
    )

    assert score_row(calls, row) == {"tool_accuracy": 1.0, "argument_match": 0.0}


def test_smoke_covers_every_tool_and_argument_combination() -> None:
    rows = load_rows(DATASET_FILES["tool_calls"])
    kinds = [(r.agent, r.expected_tool, frozenset(r.expected_args_subset)) for r in rows]
    assert set(kinds[: SMOKE_ROWS["tool_calls"]]) == set(kinds)
