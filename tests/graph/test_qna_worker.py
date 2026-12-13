"""The qna worker subgraph, end to end with a scripted model and an in-memory catalog."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolCall, ToolMessage

from shopassist.agents.context import RequestContext
from shopassist.agents.specs import SPECS
from shopassist.agents.state import WorkerResult
from shopassist.agents.worker import build_worker
from shopassist.domain.models import ReviewSnippet
from tests.fakes.context import fake_context
from tests.fakes.llm import ScriptedChatModel, report_reply, tool_call, tool_call_reply
from tests.fakes.ports import FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
HEADPHONES = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")
REVIEW = ReviewSnippet(
    "B0EAR00001", 5.0, "Great battery", "Battery easily lasts a week of commuting."
)
QNA = SPECS["qna"]


def _context(asins: list[str]) -> RequestContext:
    return fake_context(FakeIndex(asins, reviews=[REVIEW]), FakeCatalog([EARBUDS, HEADPHONES]))


async def _run(
    replies: list[AIMessage], asins: list[str] | None = None
) -> tuple[dict[str, Any], ScriptedChatModel]:
    model = ScriptedChatModel(replies=replies)
    worker = build_worker(QNA, model)
    context = _context(asins if asins is not None else [EARBUDS.asin, HEADPHONES.asin])
    state = await worker.ainvoke({"task": "Find wireless earbuds"}, context.to_config())
    assert model.replies == [], "every scripted reply should have been used"
    return state, model


async def test_reported_references_are_limited_to_retrieved_products_once_each() -> None:
    state, model = await _run(
        [
            tool_call_reply(tool_call("search_products", "c1", query="wireless earbuds")),
            report_reply(
                "done", "Voltix Buds Pro, $49.99", [EARBUDS.asin, "B0MADEUP01", EARBUDS.asin]
            ),
        ]
    )

    assert state["result"] == WorkerResult(
        status="done", summary="Voltix Buds Pro, $49.99", references=[EARBUDS.asin]
    )
    assert state["retrieved_asins"] == [EARBUDS.asin, HEADPHONES.asin]
    # The second call sees the search results, with ASINs the model can act on.
    observation = model.sent[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.content.startswith(f"[{EARBUDS.asin}] Voltix Buds Pro | $49.99")


async def test_done_without_valid_references_cites_the_retrieved_products() -> None:
    state, _ = await _run(
        [
            tool_call_reply(tool_call("search_products", "c1", query="earbuds")),
            report_reply("done", "Two options found.", ["B0MADEUP01"]),
        ]
    )

    assert state["result"].references == [EARBUDS.asin, HEADPHONES.asin]


async def test_done_with_empty_references_does_not_attach_unrelated_products() -> None:
    state, _ = await _run(
        [
            tool_call_reply(tool_call("search_products", "c1", query="webcam")),
            report_reply("done", "No webcam matches.", []),
        ]
    )

    assert state["result"] == WorkerResult(
        status="done", summary="No webcam matches.", references=[]
    )


async def test_needs_user_input_keeps_no_fallback_references() -> None:
    state, _ = await _run([report_reply("needs_user_input", "Which budget?", [])])

    assert state["result"] == WorkerResult(
        status="needs_user_input", summary="Which budget?", references=[]
    )


async def test_plain_text_reply_finishes_with_the_retrieved_products() -> None:
    state, _ = await _run(
        [
            tool_call_reply(tool_call("search_products", "c1", query="earbuds")),
            AIMessage(content="The Voltix Buds Pro cost $49.99."),
        ]
    )

    assert state["result"] == WorkerResult(
        status="done",
        summary="The Voltix Buds Pro cost $49.99.",
        references=[EARBUDS.asin, HEADPHONES.asin],
    )


async def test_parallel_calls_all_run_and_their_asins_merge_in_order() -> None:
    state, model = await _run(
        [
            tool_call_reply(
                tool_call("search_reviews", "c1", query="battery", asins=[EARBUDS.asin]),
                tool_call("search_products", "c2", query="headphones"),
            ),
            report_reply("done", "Summary", [HEADPHONES.asin, EARBUDS.asin]),
        ]
    )

    observations = model.sent[1][-2:]
    assert [m.tool_call_id for m in observations if isinstance(m, ToolMessage)] == ["c1", "c2"]
    assert state["retrieved_asins"] == [EARBUDS.asin, HEADPHONES.asin]
    assert state["result"].references == [HEADPHONES.asin, EARBUDS.asin]


def _early_report(summary: str, references: list[str]) -> ToolCall:
    """A `WorkerResult` call for a reply that also calls other tools."""
    return tool_call("WorkerResult", "r1", status="done", summary=summary, references=references)


async def test_a_report_sent_with_a_search_is_ignored_until_the_search_has_run() -> None:
    state, model = await _run(
        [
            tool_call_reply(
                tool_call("search_products", "c1", query="earbuds"),
                _early_report("Probably some earbuds.", []),
            ),
            report_reply("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin]),
        ]
    )

    searched, too_early = model.sent[1][-2:]
    assert (searched.tool_call_id, searched.status) == ("c1", "success")
    assert (too_early.tool_call_id, too_early.status) == ("r1", "error")
    assert too_early.content.startswith("ERROR[report_too_early]: WorkerResult was sent")
    assert state["result"] == WorkerResult(
        status="done", summary="Voltix Buds Pro, $49.99", references=[EARBUDS.asin]
    )


async def test_forced_result_keeps_a_report_sent_with_another_call() -> None:
    searches = [
        tool_call_reply(tool_call("search_products", f"c{i}", query=f"earbuds {i}"))
        for i in range(QNA.max_steps)
    ]
    # Only WorkerResult is bound at the step cap, so the search can't run and the report stands.
    forced = tool_call_reply(
        tool_call("search_products", "extra", query="more earbuds"),
        _early_report("Best I found: Voltix Buds Pro.", [EARBUDS.asin]),
    )

    state, _ = await _run([*searches, forced])

    assert state["result"] == WorkerResult(
        status="done", summary="Best I found: Voltix Buds Pro.", references=[EARBUDS.asin]
    )


async def test_stock_check_is_kept_as_evidence_for_the_coordinator() -> None:
    state, _ = await _run(
        [
            tool_call_reply(tool_call("check_availability", "c1", asins=[EARBUDS.asin])),
            report_reply("done", "Voltix Buds Pro is in stock.", [EARBUDS.asin]),
        ]
    )

    assert state["result"].references == [EARBUDS.asin]
    assert state["scratchpad"][-2].artifact["evidence"] == [
        (EARBUDS.asin, f"[{EARBUDS.asin}] wh-east 100 (total 100)")
    ]


async def test_product_searches_past_the_limit_are_refused_without_searching() -> None:
    index = FakeIndex([EARBUDS.asin])
    context = fake_context(index, FakeCatalog([EARBUDS]))
    model = ScriptedChatModel(
        replies=[
            tool_call_reply(
                # Refused for its arguments, so it ran nothing and doesn't count.
                tool_call("search_products", "bad", query="webcam", max_price=0),
                tool_call("search_products", "a0", query="webcam"),
                tool_call("search_products", "a1", query="usb camera"),
            ),
            tool_call_reply(
                tool_call("search_products", "b0", query="video call camera"),
                tool_call("search_products", "b1", query="Logitech C270"),
            ),
            report_reply("done", "No webcam fits.", []),
        ]
    )
    worker = build_worker(QNA, model)

    await worker.ainvoke({"task": "Find a webcam under $50"}, context.to_config())

    assert [query for query, _ in index.product_queries] == [
        "webcam",
        "usb camera",
        "video call camera",
    ]
    *_, ran, refused = model.sent[2]
    assert isinstance(ran, ToolMessage)
    assert (ran.tool_call_id, ran.status) == ("b0", "success")
    assert isinstance(refused, ToolMessage)
    assert refused.tool_call_id == "b1"
    assert refused.text.startswith(
        "ERROR[call_limit]: search_products can be called at most 3 times per task."
    )


async def test_step_cap_forces_result_with_only_worker_result_bound() -> None:
    searches = [
        tool_call_reply(tool_call("search_products", f"c{i}", query=f"earbuds {i}"))
        for i in range(QNA.max_steps)
    ]
    state, model = await _run([*searches, AIMessage(content="Best I found: Voltix Buds Pro.")])

    assert len(model.sent) == QNA.max_steps + 1
    assert model.bound_tools[0] == [
        "search_products",
        "search_reviews",
        "get_product_details",
        "check_availability",
        "WorkerResult",
    ]
    assert model.bound_tools[-1] == ["WorkerResult"]
    assert state["result"].summary == "Best I found: Voltix Buds Pro."


async def test_bad_tool_calls_become_observations_and_the_worker_recovers() -> None:
    state, model = await _run(
        [
            tool_call_reply(
                tool_call("search_products", "c1", query="earbuds", top_k=50),
                tool_call("check_warranty", "c2", asin=EARBUDS.asin),
            ),
            tool_call_reply(tool_call("search_products", "c3", query="earbuds", top_k=5)),
            report_reply("done", "Voltix Buds Pro", [EARBUDS.asin]),
        ]
    )

    bad_args, unknown_tool = model.sent[1][-2:]
    assert (
        bad_args.content
        == "ERROR[invalid_arguments]: top_k: Input should be less than or equal to 10"
    )
    assert unknown_tool.content == "ERROR[unknown_tool]: there is no tool named 'check_warranty'"
    assert state["result"].references == [EARBUDS.asin]


async def test_provider_refusal_fails_the_task_as_declined() -> None:
    refusal = AIMessage(content="", response_metadata={"finish_reason": "content_filter"})

    state, _ = await _run([refusal])

    assert state["result"] == WorkerResult(status="failed", summary="declined", references=[])


@pytest.mark.parametrize(
    "reply",
    [
        report_reply("finished", "Looks good.", []),
        report_reply("done", "   ", []),
        tool_call_reply(
            tool_call("WorkerResult", "r", status="done", summary="OK", references=None)
        ),
        tool_call_reply(
            _early_report("Done", []),
            tool_call("WorkerResult", "r2", status="failed", summary="Failed"),
        ),
        AIMessage(
            "Done",
            invalid_tool_calls=[
                {"name": "WorkerResult", "args": "{", "id": "r", "error": "Invalid JSON"}
            ],
        ),
    ],
)
async def test_malformed_reports_cannot_become_successes(reply: AIMessage) -> None:
    state, _ = await _run([tool_call_reply(tool_call("search_products", "s", query="buds")), reply])

    assert state["result"] == WorkerResult(status="failed", summary="Invalid worker report.")


async def test_empty_reply_fails_task() -> None:
    state, _ = await _run([AIMessage(content="")])

    assert state["result"] == WorkerResult(
        status="failed", summary="The worker gave no answer.", references=[]
    )
