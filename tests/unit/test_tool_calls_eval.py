from langchain_core.messages import AIMessage

from evals.cli import TOOL_CALLS_DATASET
from evals.evaluators.tool_calls import (
    ToolCallRow,
    args_match,
    evaluate,
    format_report,
    load_rows,
    score_row,
)
from shopassist.agents.specs import SPECS
from shopassist.agents.state import WorkerResult
from shopassist.agents.worker import build_worker
from shopassist.llm.gateway import LLMGateway
from tests.fakes.llm import ScriptedChatModel, tool_call, tool_call_reply

REVIEWS_ROW = ToolCallRow(
    agent="qna",
    task="What do owners say about B0AAAAAAAA and B0BBBBBBBB?",
    expected_tool="search_reviews",
    expected_args_subset={"asins": ["B0AAAAAAAA", "B0BBBBBBBB"]},
)


def test_scalar_arguments_must_appear_in_a_call_to_the_expected_tool() -> None:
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


def test_a_list_argument_given_as_another_type_is_a_miss_not_a_crash() -> None:
    for value in (None, 7, "B0AAAAAAAA"):
        found = [tool_call("search_reviews", "c1", query="q", asins=value)]

        assert not args_match(found, "search_reviews", {"asins": ["B0AAAAAAAA"]})


def test_a_wrong_first_tool_scores_zero_on_both_metrics() -> None:
    wrong = [
        tool_call("search_products", "c1", query="q"),
        tool_call("search_reviews", "c2", query="q", asins=["B0AAAAAAAA", "B0BBBBBBBB"]),
    ]

    assert score_row(wrong, REVIEWS_ROW) == {"tool_accuracy": 0.0, "argument_match": 0.0}
    assert score_row([], REVIEWS_ROW) == {"tool_accuracy": 0.0, "argument_match": 0.0}


async def test_only_the_first_model_reply_is_used_and_no_tool_runs() -> None:
    first = tool_call_reply(tool_call("search_reviews", "c1", query="q", asins=["B0AAAAAAAA"]))
    model = ScriptedChatModel(replies=[first, AIMessage(content="never sent")])
    worker = build_worker(SPECS["qna"], LLMGateway({"agent-default": model}))

    results = await evaluate([REVIEWS_ROW], {"qna": worker})

    assert len(model.sent) == 1
    assert results[0].scores == {"tool_accuracy": 1.0, "argument_match": 0.0}
    report = format_report(results)
    assert "| qna | 1 | 1.000 | 0.000 |" in report
    assert 'expected search_reviews {"asins": ["B0AAAAAAAA", "B0BBBBBBBB"]}' in report


def test_every_dataset_row_names_a_real_tool_and_real_arguments() -> None:
    rows = load_rows(TOOL_CALLS_DATASET)

    for row in rows:
        schemas = {t.name: t.tool.tool_call_schema for t in SPECS[row.agent].tools}
        schemas["WorkerResult"] = WorkerResult
        arguments = schemas[row.expected_tool].model_json_schema()["properties"]
        assert row.expected_args_subset.keys() <= arguments.keys(), row.task
